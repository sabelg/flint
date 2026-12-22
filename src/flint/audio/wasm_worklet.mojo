"""Freestanding Zero-Allocation Pure-Mojo WASM `AudioWorklet` Render Kernel (`flint.audio.wasm_worklet`).

Compiles cleanly both natively and to freestanding `wasm32` linear memory with
zero heap allocations, zero OS syscalls, and exact 128-sample Web Audio quanta:
  - `WasmAudioEngine`: fixed-capacity POD audio kernel combining Flint's pure-Mojo
    `Cycles` voice synth & pattern sequencer, `CytomicSVF`, `ModalResonator`,
    4x4 Unitary Householder FDN reverb (matching `StereoReverbFDN` prime delays
    `1499, 1877, 2237, 2683`), and zero-alloc 5:1 QOA streaming (`QoaLms` /
    `QoaStreamCursor` slice decoder).
  - C-ABI `@export` entry points:
      `flint_audio_engine_size`, `flint_audio_init`, `flint_audio_render_128`,
      `flint_audio_note_on`, `flint_audio_set_param`, `flint_audio_feed_qoa`,
      `flint_audio_get_telemetry`.
"""
from std.collections import List
from std.math import abs, cos, exp, floor, isfinite, log10, max, min, sin, sqrt, tan
from std.sys import size_of
from flint.platform.dsp import (
    CytomicSVF,
    DSP_PI,
    DSP_TAU,
    ModalResonator,
    equal_power_gains,
    hash_white_noise,
    poly_blep_pulse,
    poly_blep_saw,
    soft_clip_tanh,
    tube_saturate,
)
from flint.audio.qoa import QOA_MAGIC, QOA_SLICE_LEN, QoaLms
from flint.cycles.pattern import CyclesEventTrigger

comptime WASM_QUANTUM_FRAMES: Int = 128
comptime WASM_MAX_VOICES: Int = 16
comptime WASM_MAX_PATTERN_STEPS: Int = 64
comptime WASM_QOA_BUF_BYTES: Int = 65536
comptime WASM_TELEM_FLOATS: Int = 32
comptime WASM_TELEM_EXT_FLOATS: Int = 41  # 0..31 base + 32 RT60 + 33..38 per-bus RMS + 39 integrated LUFS + 40 short-term LUFS

# Built-in voice kinds (aligned with `flint.cycles.synth`)
comptime WASM_VOICE_NONE: Int = 0
comptime WASM_VOICE_BD: Int = 1
comptime WASM_VOICE_SN: Int = 2
comptime WASM_VOICE_HH: Int = 3
comptime WASM_VOICE_OH: Int = 4
comptime WASM_VOICE_CP: Int = 5
comptime WASM_VOICE_BELL: Int = 10
comptime WASM_VOICE_MODAL: Int = 12
comptime WASM_VOICE_SINE: Int = 20
comptime WASM_VOICE_SAW: Int = 21
comptime WASM_VOICE_SQUARE: Int = 22
comptime WASM_VOICE_TRI: Int = 23
comptime WASM_VOICE_BASS: Int = 25
comptime WASM_VOICE_FM: Int = 28
comptime WASM_VOICE_NOISE: Int = 29
comptime WASM_VOICE_VOICE: Int = 30  # Formant vocal voice routed directly to `WASM_BUS_VOICE` (`#063`)

# Parameter IDs for `flint_audio_set_param`
comptime WASM_PARAM_MASTER_GAIN: Int = 0
comptime WASM_PARAM_CPS: Int = 1
comptime WASM_PARAM_CUTOFF_HZ: Int = 2
comptime WASM_PARAM_RESONANCE: Int = 3
comptime WASM_PARAM_REVERB_WET: Int = 4
comptime WASM_PARAM_REVERB_FEEDBACK: Int = 5
comptime WASM_PARAM_REVERB_DAMP: Int = 6
comptime WASM_PARAM_PATTERN_ENABLED: Int = 7
comptime WASM_PARAM_QOA_GAIN: Int = 8
comptime WASM_PARAM_WIND_SPEED: Int = 9
comptime WASM_PARAM_RAIN_INTENSITY: Int = 10
comptime WASM_PARAM_FOLIAGE_DENSITY: Int = 11
comptime WASM_PARAM_VEHICLE_RPM: Int = 12
comptime WASM_PARAM_VEHICLE_THROTTLE: Int = 13
comptime WASM_PARAM_VEHICLE_SLIP: Int = 14
comptime WASM_PARAM_FOA_GAIN: Int = 15
comptime WASM_PARAM_CTRL_BASE: Int = 16  # 16..31 -> reactive ctrl[0..15]
comptime WASM_PARAM_BUS_GAIN_BASE: Int = 32  # 32..37 -> 6-bus mixer gains (MASTER..UI)
comptime WASM_PARAM_SWING: Int = 38
comptime WASM_PARAM_PORTAL_OPENNESS: Int = 39

comptime WASM_NUM_BUSES: Int = 6
comptime WASM_BUS_MASTER: Int = 0
comptime WASM_BUS_SFX: Int = 1
comptime WASM_BUS_MUSIC: Int = 2
comptime WASM_BUS_VOICE: Int = 3
comptime WASM_BUS_AMBIENT: Int = 4
comptime WASM_BUS_UI: Int = 5

# Telemetry float indices returned by `flint_audio_get_telemetry`
comptime WASM_TELEM_BPM_PHASE: Int = 0
comptime WASM_TELEM_CYCLE_PHASE: Int = 1
comptime WASM_TELEM_BEAT_PULSE: Int = 2
comptime WASM_TELEM_BAR_INDEX: Int = 3
comptime WASM_TELEM_KICK_ENV: Int = 4
comptime WASM_TELEM_SNARE_ENV: Int = 5
comptime WASM_TELEM_HAT_ENV: Int = 6
comptime WASM_TELEM_SUB_BAND: Int = 7
comptime WASM_TELEM_MID_BAND: Int = 8
comptime WASM_TELEM_HIGH_BAND: Int = 9
comptime WASM_TELEM_RMS: Int = 10
comptime WASM_TELEM_PEAK: Int = 11
comptime WASM_TELEM_LUFS_APPROX: Int = 12
comptime WASM_TELEM_ACTIVE_VOICES: Int = 13
comptime WASM_TELEM_QOA_PLAYING: Int = 14
comptime WASM_TELEM_QUANTUMS: Int = 15
comptime WASM_TELEM_BAND_0: Int = 16
comptime WASM_TELEM_BAND_1: Int = 17
comptime WASM_TELEM_BAND_2: Int = 18
comptime WASM_TELEM_BAND_3: Int = 19
comptime WASM_TELEM_BAND_4: Int = 20
comptime WASM_TELEM_BAND_5: Int = 21
comptime WASM_TELEM_BAND_6: Int = 22
comptime WASM_TELEM_BAND_7: Int = 23
comptime WASM_TELEM_BUS_PEAK_0: Int = 24
comptime WASM_TELEM_BUS_PEAK_1: Int = 25
comptime WASM_TELEM_BUS_PEAK_2: Int = 26
comptime WASM_TELEM_BUS_PEAK_3: Int = 27
comptime WASM_TELEM_BUS_PEAK_4: Int = 28
comptime WASM_TELEM_BUS_PEAK_5: Int = 29
comptime WASM_TELEM_SPECTRAL_CENTROID_HZ: Int = 30
comptime WASM_TELEM_TRUE_PEAK_DBTP: Int = 31
# Extended real-time telemetry (`#063`: max_floats = WASM_TELEM_EXT_FLOATS = 41)
comptime WASM_TELEM_ACTIVE_RT60_SEC: Int = 32
comptime WASM_TELEM_BUS_RMS_0: Int = 33
comptime WASM_TELEM_BUS_RMS_1: Int = 34
comptime WASM_TELEM_BUS_RMS_2: Int = 35
comptime WASM_TELEM_BUS_RMS_3: Int = 36
comptime WASM_TELEM_BUS_RMS_4: Int = 37
comptime WASM_TELEM_BUS_RMS_5: Int = 38
comptime WASM_TELEM_LUFS_INTEGRATED: Int = 39
comptime WASM_TELEM_LUFS_SHORT_TERM: Int = 40


struct _WasmBiquadF64(Copyable, ImplicitlyCopyable, Movable):
    """Freestanding Direct Form II Transposed Float64 biquad for ITU-R BS.1770-4 K-weighting."""
    var b0: Float64
    var b1: Float64
    var b2: Float64
    var a1: Float64
    var a2: Float64
    var z1: Float64
    var z2: Float64

    def __init__(
        out self,
        b0: Float64 = 1.0,
        b1: Float64 = 0.0,
        b2: Float64 = 0.0,
        a1: Float64 = 0.0,
        a2: Float64 = 0.0,
    ):
        self.b0 = b0
        self.b1 = b1
        self.b2 = b2
        self.a1 = a1
        self.a2 = a2
        self.z1 = 0.0
        self.z2 = 0.0

    @always_inline
    def reset(mut self):
        self.z1 = 0.0
        self.z2 = 0.0

    @always_inline
    def process(mut self, x: Float64) -> Float64:
        var y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y


struct WasmKWeightedLufsMeter(Copyable, Movable):
    """Freestanding zero-alloc ITU-R BS.1770-4 K-weighted loudness meter (`#063`).
    Implements exact Stage 1 high-shelf pre-filter + Stage 2 RLB high-pass,
    400 ms momentary window, 3 s short-term window, and integrated LUFS."""
    var pre_l: _WasmBiquadF64
    var pre_r: _WasmBiquadF64
    var rlb_l: _WasmBiquadF64
    var rlb_r: _WasmBiquadF64
    var block_frames_target: Int
    var cur_block_frames: Int
    var cur_sum_l: Float64
    var cur_sum_r: Float64
    var window_energy: Array[Float64, 16]   # 16 x 25 ms = 400 ms momentary window
    var window_idx: Int
    var window_filled: Int
    var st_energy: Array[Float64, 30]       # 30 x 100 ms = 3.0 s short-term window
    var st_idx: Int
    var st_filled: Int
    var st_sub_acc: Float64
    var st_sub_cnt: Int
    var integrated_energy_sum: Float64
    var integrated_samples: Int

    def __init__(out self, sample_rate: Float32 = 48000.0):
        self.pre_l = _WasmBiquadF64()
        self.pre_r = _WasmBiquadF64()
        self.rlb_l = _WasmBiquadF64()
        self.rlb_r = _WasmBiquadF64()
        self.block_frames_target = 1200
        self.cur_block_frames = 0
        self.cur_sum_l = 0.0
        self.cur_sum_r = 0.0
        self.window_energy = Array[Float64, 16](fill=0.0)
        self.window_idx = 0
        self.window_filled = 0
        self.st_energy = Array[Float64, 30](fill=0.0)
        self.st_idx = 0
        self.st_filled = 0
        self.st_sub_acc = 0.0
        self.st_sub_cnt = 0
        self.integrated_energy_sum = 0.0
        self.integrated_samples = 0
        self.reset(sample_rate)

    def reset(mut self, sample_rate: Float32 = 48000.0):
        var fs = Float64(_w_clamp(sample_rate, 8000.0, 192000.0, 48000.0))
        var pi_f64 = Float64(3.14159265358979323846)
        # Stage 1: pre-filter high-shelf (+3.99984 dB, f0 = 1681.974 Hz, Q = 0.707175)
        var f0_pre = Float64(1681.974450955533)
        var q_pre = Float64(0.7071752369554196)
        var vh = Float64(1.5848647011308556)
        var vb = Float64(1.2587209302325617)
        var k_pre = tan(pi_f64 * f0_pre / fs)
        var k_pre2 = k_pre * k_pre
        var a0_pre = Float64(1.0) + k_pre / q_pre + k_pre2
        var pre = _WasmBiquadF64(
            (vh + vb * k_pre / q_pre + k_pre2) / a0_pre,
            Float64(2.0) * (k_pre2 - vh) / a0_pre,
            (vh - vb * k_pre / q_pre + k_pre2) / a0_pre,
            Float64(2.0) * (k_pre2 - Float64(1.0)) / a0_pre,
            (Float64(1.0) - k_pre / q_pre + k_pre2) / a0_pre,
        )
        # Stage 2: RLB 2nd-order high-pass (f0 = 38.135 Hz, Q = 0.500327)
        var f0_rlb = Float64(38.13547087602444)
        var q_rlb = Float64(0.5003270373238773)
        var k_rlb = tan(pi_f64 * f0_rlb / fs)
        var k_rlb2 = k_rlb * k_rlb
        var a0_rlb = Float64(1.0) + k_rlb / q_rlb + k_rlb2
        var rlb = _WasmBiquadF64(
            Float64(1.0),
            Float64(-2.0),
            Float64(1.0),
            Float64(2.0) * (k_rlb2 - Float64(1.0)) / a0_rlb,
            (Float64(1.0) - k_rlb / q_rlb + k_rlb2) / a0_rlb,
        )
        self.pre_l = pre
        self.pre_r = pre
        self.rlb_l = rlb
        self.rlb_r = rlb
        self.block_frames_target = max(64, Int(fs) // 40)  # 25 ms sub-blocks
        self.cur_block_frames = 0
        self.cur_sum_l = 0.0
        self.cur_sum_r = 0.0
        for i in range(16):
            self.window_energy[i] = 0.0
        self.window_idx = 0
        self.window_filled = 0
        for i in range(30):
            self.st_energy[i] = 0.0
        self.st_idx = 0
        self.st_filled = 0
        self.st_sub_acc = 0.0
        self.st_sub_cnt = 0
        self.integrated_energy_sum = 0.0
        self.integrated_samples = 0

    @always_inline
    def process_frame(mut self, l: Float32, r: Float32):
        var sl = Float64(l) if isfinite(l) else Float64(0.0)
        var sr = Float64(r) if isfinite(r) else Float64(0.0)
        var kl = self.rlb_l.process(self.pre_l.process(sl))
        var kr = self.rlb_r.process(self.pre_r.process(sr))
        if not isfinite(kl):
            kl = 0.0
        if not isfinite(kr):
            kr = 0.0
        var e_pair = 0.5 * (kl * kl + kr * kr)
        self.cur_sum_l += kl * kl
        self.cur_sum_r += kr * kr
        self.cur_block_frames += 1

        if self.window_filled >= 1 and e_pair > 1.0e-10:
            self.integrated_energy_sum += e_pair
            self.integrated_samples += 1

        if self.cur_block_frames >= self.block_frames_target:
            var mean_e = 0.5 * (self.cur_sum_l + self.cur_sum_r) / Float64(self.cur_block_frames)
            self.window_energy[self.window_idx] = mean_e
            self.window_idx = (self.window_idx + 1) & 15
            if self.window_filled < 16:
                self.window_filled += 1
            self.st_sub_acc += mean_e
            self.st_sub_cnt += 1
            if self.st_sub_cnt >= 4:
                self.st_energy[self.st_idx] = self.st_sub_acc * 0.25
                self.st_idx = (self.st_idx + 1) % 30
                if self.st_filled < 30:
                    self.st_filled += 1
                self.st_sub_acc = 0.0
                self.st_sub_cnt = 0
            self.cur_sum_l = 0.0
            self.cur_sum_r = 0.0
            self.cur_block_frames = 0

    def momentary_lufs(self) -> Float32:
        var n = self.window_filled
        if n <= 0:
            if self.cur_block_frames <= 0:
                return Float32(-100.0)
            var e0 = 0.5 * (self.cur_sum_l + self.cur_sum_r) / Float64(self.cur_block_frames)
            if e0 <= 1.0e-10:
                return Float32(-100.0)
            return Float32(max(-100.0, -0.691 + 10.0 * log10(e0)))
        var acc = Float64(0.0)
        for i in range(n):
            acc += self.window_energy[i]
        var mean_e = acc / Float64(n)
        if mean_e <= 1.0e-10:
            return Float32(-100.0)
        return Float32(max(-100.0, -0.691 + 10.0 * log10(mean_e)))

    def short_term_lufs(self) -> Float32:
        var n = self.st_filled
        if n <= 0:
            return self.momentary_lufs()
        var acc = Float64(0.0)
        for i in range(n):
            acc += self.st_energy[i]
        var mean_e = acc / Float64(n)
        if mean_e <= 1.0e-10:
            return Float32(-100.0)
        return Float32(max(-100.0, -0.691 + 10.0 * log10(mean_e)))

    def integrated_lufs(self) -> Float32:
        if self.integrated_samples <= 0:
            return self.momentary_lufs()
        var mean_e = self.integrated_energy_sum / Float64(self.integrated_samples)
        if mean_e <= 1.0e-10:
            return Float32(-100.0)
        return Float32(max(-100.0, -0.691 + 10.0 * log10(mean_e)))


@always_inline
def _w_clamp(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _w_wrap01(p: Float32) -> Float32:
    if not isfinite(p):
        return Float32(0.0)
    return p - floor(p)


@always_inline
def _w_midi_or_hz(v: Float32) -> Float32:
    """Interprets values <= 127.0 as MIDI note numbers (69 = 440 Hz) and > 127.0 as direct Hz."""
    if not isfinite(v) or v <= Float32(0.0):
        return Float32(261.6256)
    if v <= Float32(127.0):
        return Float32(440.0) * exp((v - Float32(69.0)) * Float32(0.057762265))
    return min(Float32(18000.0), v)


@always_inline
def _w_qoa_scalefactor(sf: Int) -> Int:
    var tab = Array[Int, 16](fill=0)
    tab[0] = 1; tab[1] = 7; tab[2] = 21; tab[3] = 45
    tab[4] = 84; tab[5] = 138; tab[6] = 211; tab[7] = 304
    tab[8] = 421; tab[9] = 562; tab[10] = 731; tab[11] = 928
    tab[12] = 1157; tab[13] = 1419; tab[14] = 1715; tab[15] = 2048
    return tab[sf & 15]


@always_inline
def _w_qoa_dequant(sf: Int, qr: Int) -> Int:
    var s = _w_qoa_scalefactor(sf)
    var q = qr & 7
    var mag_idx = q >> 1
    var d: Int
    if mag_idx == 0:
        d = (s * 3 + 2) >> 2
    elif mag_idx == 1:
        d = (s * 5 + 1) >> 1
    elif mag_idx == 2:
        d = (s * 9 + 1) >> 1
    else:
        d = s * 7
    return -d if (q & 1) != 0 else d


@always_inline
def _w_clamp_i16(v: Int) -> Int:
    if v < -32768:
        return -32768
    if v > 32767:
        return 32767
    return v


def wasm_voice_kind_from_name(name: String) -> Int:
    """Maps a `Cycles` sound name to a freestanding `WASM_VOICE_*` id."""
    if name == "bd" or name == "kick" or name == "808bd":
        return WASM_VOICE_BD
    if name == "sn" or name == "snare" or name == "sd":
        return WASM_VOICE_SN
    if name == "hh" or name == "hc" or name == "hat":
        return WASM_VOICE_HH
    if name == "oh" or name == "ho":
        return WASM_VOICE_OH
    if name == "cp" or name == "clap":
        return WASM_VOICE_CP
    if name == "bell" or name == "gong":
        return WASM_VOICE_BELL
    if name == "modal" or name == "wood" or name == "metal" or name == "glass":
        return WASM_VOICE_MODAL
    if name == "saw" or name == "supersaw" or name == "lead":
        return WASM_VOICE_SAW
    if name == "square" or name == "pulse":
        return WASM_VOICE_SQUARE
    if name == "tri" or name == "triangle":
        return WASM_VOICE_TRI
    if name == "bass" or name == "acid":
        return WASM_VOICE_BASS
    if name == "fm" or name == "epiano" or name == "rhodes":
        return WASM_VOICE_FM
    if name == "noise" or name == "white":
        return WASM_VOICE_NOISE
    if name == "voice" or name == "vox" or name == "speech" or name == "dialog" or name == "dialogue":
        return WASM_VOICE_VOICE
    return WASM_VOICE_SINE


@fieldwise_init
struct WasmPatternStep(Copyable, ImplicitlyCopyable, Movable):
    """Fixed-size scheduled `Cycles` onset step evaluated with zero allocations."""
    var active: Bool
    var cycle_pos: Float32  # normalized in [0, period_cycles)
    var voice_kind: Int
    var midi_or_hz: Float32
    var velocity: Float32
    var pan: Float32
    var duration_sec: Float32

    def __init__(out self):
        self.active = False
        self.cycle_pos = 0.0
        self.voice_kind = WASM_VOICE_NONE
        self.midi_or_hz = 60.0
        self.velocity = 0.8
        self.pan = 0.0
        self.duration_sec = 0.25


comptime DDSP_NOISE_BAND_CENTERS_HZ: Array[Float32, 8] = [
    Float32(180.0), Float32(360.0), Float32(720.0), Float32(1440.0),
    Float32(2880.0), Float32(4800.0), Float32(7600.0), Float32(11520.0),
]
comptime _WASM_DDSP_BAND_HZ: Array[Float32, 8] = DDSP_NOISE_BAND_CENTERS_HZ


struct WasmSynthVoice(Copyable, Movable):
    """Zero-allocation freestanding Cycles + 8-Mode ModalResonator + 8-Band CytomicSVF DDSP/Scrape voice."""
    var active: Bool
    var kind: Int
    var t: Int
    var gate: Int
    var release: Int
    var life: Int
    var freq: Float32
    var amp: Float32
    var gain_l: Float32
    var gain_r: Float32
    var room_send: Float32
    var phase0: Float32
    var phase1: Float32
    var svf: CytomicSVF
    var modes: Array[ModalResonator, 8]
    var mode_count: Int
    var ddsp_enabled: Bool
    var ddsp_svf: Array[CytomicSVF, 8]
    var ddsp_gains: Array[Float32, 8]
    var scrape_svf: CytomicSVF
    var scrape_gain: Float32
    var scrape_roughness: Float32
    var noise_attack_sec: Float32
    var noise_decay_sec: Float32
    var hardness: Float32
    var noise_seed: Int
    var is_spatial: Bool
    var bus_id: Int  # -1 = infer from kind/spatial; 0..5 = explicit WASM_BUS_* override (`#063`)
    var foa_w: Float32
    var foa_y: Float32
    var foa_z: Float32
    var foa_x: Float32

    def __init__(out self):
        self.active = False
        self.kind = WASM_VOICE_NONE
        self.t = 0
        self.gate = 0
        self.release = 1
        self.life = 0
        self.freq = 261.6256
        self.amp = 0.0
        self.gain_l = 0.7071
        self.gain_r = 0.7071
        self.room_send = 0.18
        self.phase0 = 0.0
        self.phase1 = 0.0
        self.svf = CytomicSVF()
        self.modes = Array[ModalResonator, 8](fill=ModalResonator())
        self.mode_count = 0
        self.ddsp_enabled = False
        self.ddsp_svf = Array[CytomicSVF, 8](fill=CytomicSVF())
        self.ddsp_gains = Array[Float32, 8](fill=Float32(0.0))
        self.scrape_svf = CytomicSVF()
        self.scrape_gain = 0.0
        self.scrape_roughness = 0.4
        self.noise_attack_sec = 0.005
        self.noise_decay_sec = 0.08
        self.hardness = 0.75
        self.noise_seed = 0
        self.is_spatial = False
        self.bus_id = -1
        self.foa_w = 1.0
        self.foa_y = 0.0
        self.foa_z = 0.0
        self.foa_x = 1.0

    def trigger_foley_recipe(
        mut self,
        recipe: WasmFoleyParams,
        pitch_scale: Float32,
        velocity: Float32,
        pan: Float32,
        sample_rate: Float32,
        seed: Int,
    ):
        """Triggers full 40-float 8-mode + 8-band CytomicSVF DDSP noise + resonant scrape foley recipe."""
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        var vel = _w_clamp(velocity, 0.01, 2.0, 0.8)
        var pg = equal_power_gains(_w_clamp(pan, -1.0, 1.0, 0.0))
        var base_hz = _w_clamp(recipe.base_freq_hz * pitch_scale, 45.0, 4800.0, recipe.base_freq_hz)

        self.active = True
        self.kind = WASM_VOICE_MODAL
        self.t = 0
        self.freq = base_hz
        self.amp = vel * Float32(0.48)
        self.gain_l = pg[0]
        self.gain_r = pg[1]
        self.room_send = Float32(0.22)
        self.phase0 = 0.0
        self.phase1 = 0.0
        self.noise_seed = seed
        self.is_spatial = False
        self.bus_id = WASM_BUS_SFX
        self.foa_w = 1.0
        self.foa_y = 0.0
        self.foa_z = 0.0
        self.foa_x = 1.0
        self.hardness = _w_clamp(recipe.hardness, 0.05, 1.0, 0.75)

        var max_tau = Float32(0.08)
        for i in range(8):
            var r = _w_clamp(recipe.mode_ratios[i], 0.25, 24.0, Float32(1.0 + Float32(i) * 0.6))
            var tau = _w_clamp(recipe.mode_decays_sec[i], 0.01, 4.0, recipe.base_decay_sec)
            var g = _w_clamp(recipe.mode_gains[i], 0.0, 2.0, Float32(0.5))
            var mf = min(sr * Float32(0.45), base_hz * r)
            self.modes[i] = ModalResonator(mf, tau, g, sr)
            if tau > max_tau:
                max_tau = tau
        self.mode_count = 8

        var bands_hz = materialize[_WASM_DDSP_BAND_HZ]()
        var any_ddsp = False
        for b in range(8):
            var nb_g = _w_clamp(recipe.noise_bands[b], 0.0, 2.0, 0.0)
            self.ddsp_gains[b] = nb_g
            self.ddsp_svf[b] = CytomicSVF(min(sr * Float32(0.45), bands_hz[b]), Float32(2.0), sr)
            if nb_g > Float32(1.0e-4):
                any_ddsp = True
        self.scrape_gain = _w_clamp(recipe.scrape_gain, 0.0, 2.0, 0.0)
        self.scrape_roughness = _w_clamp(recipe.scrape_roughness, 0.05, 1.0, 0.4)
        var sc_hz = _w_clamp(recipe.scrape_center_hz, 120.0, sr * Float32(0.45), 2200.0)
        var sc_q = _w_clamp(recipe.scrape_q, 0.5, 12.0, 2.4)
        self.scrape_svf = CytomicSVF(sc_hz, sc_q, sr)
        self.noise_attack_sec = _w_clamp(recipe.noise_attack_sec, 0.0005, 0.25, 0.005)
        self.noise_decay_sec = _w_clamp(recipe.noise_decay_sec, 0.01, 2.0, 0.08)
        self.ddsp_enabled = any_ddsp or self.scrape_gain > Float32(1.0e-4)

        var total_tau = max(max_tau, self.noise_decay_sec)
        self.life = Int(min(Float32(3.5), total_tau * Float32(4.2)) * sr)
        self.gate = self.life
        self.release = 1

    def trigger(
        mut self,
        kind: Int,
        midi_or_hz: Float32,
        velocity: Float32,
        pan: Float32,
        duration_sec: Float32,
        sample_rate: Float32,
        cutoff_hz: Float32,
        resonance: Float32,
        seed: Int,
    ):
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        var vel = _w_clamp(velocity, 0.01, 2.0, 0.8)
        var dur = _w_clamp(duration_sec, 0.02, 8.0, 0.25)
        var f = _w_midi_or_hz(midi_or_hz)
        var pg = equal_power_gains(_w_clamp(pan, -1.0, 1.0, 0.0))

        self.active = True
        self.kind = kind
        self.t = 0
        self.freq = f
        self.amp = vel * Float32(0.48)
        self.gain_l = pg[0]
        self.gain_r = pg[1]
        self.room_send = Float32(0.22) if (kind >= WASM_VOICE_SINE or kind == WASM_VOICE_BELL or kind == WASM_VOICE_MODAL) else Float32(0.10)
        self.phase0 = 0.0
        self.phase1 = 0.0
        self.noise_seed = seed
        self.mode_count = 0
        self.ddsp_enabled = False
        self.scrape_gain = Float32(0.0)
        self.hardness = Float32(0.75)
        self.is_spatial = False
        self.bus_id = WASM_BUS_VOICE if kind == WASM_VOICE_VOICE else -1
        self.foa_w = 1.0
        self.foa_y = 0.0
        self.foa_z = 0.0
        self.foa_x = 1.0

        var q = Float32(0.707) + _w_clamp(resonance, 0.0, 1.0, 0.15) * Float32(10.0)
        var fc = _w_clamp(cutoff_hz, 80.0, sr * Float32(0.45), 6000.0)
        self.svf = CytomicSVF(fc, q, sr)

        if kind == WASM_VOICE_BD:
            self.life = Int(Float32(0.55) * sr)
            self.gate = self.life
            self.release = 1
        elif kind == WASM_VOICE_SN:
            self.life = Int(Float32(0.30) * sr)
            self.gate = self.life
            self.release = 1
            self.svf.set_params(1800.0, 1.1, sr)
        elif kind == WASM_VOICE_HH:
            self.life = Int(Float32(0.10) * sr)
            self.gate = self.life
            self.release = 1
            self.svf.set_params(7500.0, 0.85, sr)
        elif kind == WASM_VOICE_OH:
            self.life = Int(Float32(0.45) * sr)
            self.gate = self.life
            self.release = 1
            self.svf.set_params(7000.0, 0.85, sr)
        elif kind == WASM_VOICE_CP:
            self.life = Int(Float32(0.28) * sr)
            self.gate = self.life
            self.release = 1
            self.svf.set_params(1250.0, 2.2, sr)
        elif kind == WASM_VOICE_BELL or kind == WASM_VOICE_MODAL:
            var ratios = Array[Float32, 6](fill=1.0)
            ratios[0] = 1.000; ratios[1] = 1.583; ratios[2] = 2.241
            ratios[3] = 2.917; ratios[4] = 3.762; ratios[5] = 4.614
            var gains = Array[Float32, 6](fill=1.0)
            gains[0] = 1.00; gains[1] = 0.72; gains[2] = 0.54
            gains[3] = 0.38; gains[4] = 0.28; gains[5] = 0.18
            var base_tau = Float32(1.1) if kind == WASM_VOICE_BELL else max(Float32(0.08), dur)
            for i in range(6):
                var tau = base_tau / (Float32(1.0) + Float32(i) * Float32(0.45))
                self.modes[i] = ModalResonator(f * ratios[i], tau, gains[i], sr)
            self.mode_count = 6
            self.life = Int(min(Float32(2.8), base_tau * Float32(4.2)) * sr)
            self.gate = self.life
            self.release = 1
        else:
            self.gate = max(64, Int(dur * sr))
            self.release = max(64, Int(Float32(0.08) * sr))
            self.life = self.gate + self.release
            if kind == WASM_VOICE_BASS:
                self.svf.set_params(min(fc, Float32(1200.0)), max(q, Float32(3.2)), sr)

    @always_inline
    def _env(self, sr: Float32) -> Float32:
        var att = max(Float32(1.0), Float32(0.003) * sr)
        var level = Float32(1.0)
        if Float32(self.t) < att:
            level = Float32(self.t) / att
        if self.t >= self.gate:
            var r = Float32(self.t - self.gate) / Float32(max(1, self.release))
            var rem = max(Float32(0.0), Float32(1.0) - r)
            level *= rem * rem
        return level

    @always_inline
    def step(mut self, sr: Float32) -> Float32:
        if not self.active:
            return Float32(0.0)
        var ts = Float32(self.t) / sr
        var k = self.kind
        var noise = hash_white_noise(self.noise_seed + self.t * 3 + 17)
        var x = Float32(0.0)

        if k == WASM_VOICE_BD:
            var f = Float32(48.0) + Float32(125.0) * exp(-ts * Float32(32.0))
            self.phase0 = _w_wrap01(self.phase0 + f / sr)
            x = sin(self.phase0 * DSP_TAU) * exp(-ts * Float32(6.5)) + noise * exp(-ts * Float32(340.0)) * Float32(0.32)
            x = tube_saturate(x * Float32(1.25), Float32(1.4)) * Float32(1.4)
        elif k == WASM_VOICE_SN:
            var f = Float32(185.0) * (Float32(1.0) + Float32(0.4) * exp(-ts * Float32(55.0)))
            self.phase0 = _w_wrap01(self.phase0 + f / sr)
            var tone = sin(self.phase0 * DSP_TAU) * exp(-ts * Float32(22.0)) * Float32(0.55)
            _ = self.svf.process(noise)
            var rattle = (self.svf.hp + self.svf.bp * Float32(0.6)) * exp(-ts * Float32(13.0)) * Float32(0.9)
            x = tube_saturate(tone + rattle, Float32(1.2))
        elif k == WASM_VOICE_HH or k == WASM_VOICE_OH:
            var metal = Float32(0.0)
            var p1 = _w_wrap01(Float32(self.t) * Float32(410.6) / sr)
            var p2 = _w_wrap01(Float32(self.t) * Float32(608.8) / sr)
            var p3 = _w_wrap01(Float32(self.t) * Float32(739.2) / sr)
            var p4 = _w_wrap01(Float32(self.t) * Float32(1045.4) / sr)
            metal += Float32(1.0) if p1 < Float32(0.5) else Float32(-1.0)
            metal += Float32(1.0) if p2 < Float32(0.5) else Float32(-1.0)
            metal += Float32(1.0) if p3 < Float32(0.5) else Float32(-1.0)
            metal += Float32(1.0) if p4 < Float32(0.5) else Float32(-1.0)
            _ = self.svf.process(metal * Float32(0.14) + noise * Float32(0.5))
            var decay = Float32(46.0) if k == WASM_VOICE_HH else Float32(7.0)
            x = self.svf.hp * exp(-ts * decay) * Float32(1.3)
        elif k == WASM_VOICE_CP:
            var env = Float32(0.0)
            for i in range(3):
                var tt = ts - Float32(i) * Float32(0.011)
                if tt >= Float32(0.0):
                    env += exp(-tt * Float32(190.0))
            if ts > Float32(0.022):
                env += exp(-(ts - Float32(0.022)) * Float32(16.0)) * Float32(0.55)
            _ = self.svf.process(noise)
            x = self.svf.bp * env * Float32(1.5)
        elif k == WASM_VOICE_BELL or k == WASM_VOICE_MODAL:
            var exc_len = max(1, Int((Float32(1.1) - self.hardness) * Float32(8.0))) if self.ddsp_enabled else 4
            var exc = Float32(1.0) if self.t < exc_len else Float32(0.0)
            for i in range(self.mode_count):
                x += self.modes[i].step(exc)
            x *= Float32(1.8)
            if self.ddsp_enabled:
                var atk = Float32(1.0) - exp(-ts / max(Float32(0.0005), self.noise_attack_sec))
                var dec = exp(-ts / max(Float32(0.01), self.noise_decay_sec))
                var n_env = atk * dec
                var ddsp_sum = Float32(0.0)
                for b in range(8):
                    if self.ddsp_gains[b] > Float32(1.0e-4):
                        _ = self.ddsp_svf[b].process(noise)
                        ddsp_sum += self.ddsp_svf[b].bp * self.ddsp_gains[b]
                var scrape_s = Float32(0.0)
                if self.scrape_gain > Float32(1.0e-4):
                    _ = self.scrape_svf.process(noise)
                    var rough_s = Float32(0.25) + Float32(0.75) * self.scrape_roughness
                    var s_env = exp(-ts / max(Float32(0.04), self.noise_decay_sec * Float32(1.5)))
                    scrape_s = self.scrape_svf.bp * self.scrape_gain * rough_s * s_env
                x += ddsp_sum * n_env * Float32(0.45) + scrape_s * Float32(0.40)
        elif k == WASM_VOICE_SAW or k == WASM_VOICE_BASS:
            var dt = self.freq / sr
            self.phase0 = _w_wrap01(self.phase0 + dt)
            x = poly_blep_saw(self.phase0, dt)
            if k == WASM_VOICE_BASS and self.t % 16 == 0:
                var sweep = Float32(160.0) + Float32(2200.0) * exp(-ts * Float32(10.0))
                self.svf.set_params(sweep, Float32(3.8), sr)
            x = self.svf.process(x) * self._env(sr) * Float32(0.85)
        elif k == WASM_VOICE_SQUARE:
            var dt = self.freq / sr
            self.phase0 = _w_wrap01(self.phase0 + dt)
            x = self.svf.process(poly_blep_pulse(self.phase0, dt, 0.5)) * self._env(sr) * Float32(0.65)
        elif k == WASM_VOICE_TRI:
            self.phase0 = _w_wrap01(self.phase0 + self.freq / sr)
            x = (Float32(1.0) - Float32(4.0) * abs(self.phase0 - Float32(0.5))) * self._env(sr)
        elif k == WASM_VOICE_FM:
            self.phase0 = _w_wrap01(self.phase0 + self.freq / sr)
            self.phase1 = _w_wrap01(self.phase1 + self.freq * Float32(2.0) / sr)
            var idx = Float32(0.6) + Float32(2.4) * exp(-ts * Float32(5.0))
            x = sin(self.phase0 * DSP_TAU + sin(self.phase1 * DSP_TAU) * idx) * exp(-ts * Float32(1.4)) * self._env(sr) * Float32(0.75)
        elif k == WASM_VOICE_NOISE:
            x = self.svf.process(noise) * self._env(sr) * Float32(0.45)
        elif k == WASM_VOICE_VOICE:
            # Formant-filtered glottal sawtooth voice routed to `WASM_BUS_VOICE` (`#063`)
            var dt = self.freq / sr
            self.phase0 = _w_wrap01(self.phase0 + dt)
            self.phase1 = _w_wrap01(self.phase1 + Float32(5.2) / sr)
            var vib = Float32(1.0) + Float32(0.012) * sin(self.phase1 * DSP_TAU)
            var glot = poly_blep_saw(_w_wrap01(self.phase0 * vib), dt) + Float32(0.35) * sin(self.phase0 * DSP_TAU)
            if self.t == 0:
                self.svf.set_params(min(sr * Float32(0.42), Float32(820.0)), Float32(3.2), sr)
            _ = self.svf.process(glot)
            x = (self.svf.bp * Float32(1.25) + self.svf.lp * Float32(0.35)) * self._env(sr) * Float32(0.75)
        else:
            # WASM_VOICE_SINE
            self.phase0 = _w_wrap01(self.phase0 + self.freq / sr)
            x = sin(self.phase0 * DSP_TAU) * self._env(sr)

        self.t += 1
        if self.t >= self.life:
            self.active = False
        var out = x * self.amp
        return out if isfinite(out) else Float32(0.0)


struct WasmFdnReverb(Copyable, Movable):
    """Zero-allocation inline 4x4 Unitary Householder FDN reverb matching `StereoReverbFDN`
    mutually-prime delay lines (`1499, 1877, 2237, 2683`) with zipper-free parameter slewing."""
    var line0: Array[Float32, 1499]
    var line1: Array[Float32, 1877]
    var line2: Array[Float32, 2237]
    var line3: Array[Float32, 2683]
    var idx0: Int
    var idx1: Int
    var idx2: Int
    var idx3: Int
    var lp0: Float32
    var lp1: Float32
    var lp2: Float32
    var lp3: Float32
    var feedback: Float32
    var target_feedback: Float32
    var damp: Float32
    var target_damp: Float32
    var wet: Float32
    var target_wet: Float32

    def __init__(out self):
        self.line0 = Array[Float32, 1499](fill=0.0)
        self.line1 = Array[Float32, 1877](fill=0.0)
        self.line2 = Array[Float32, 2237](fill=0.0)
        self.line3 = Array[Float32, 2683](fill=0.0)
        self.idx0 = 0
        self.idx1 = 0
        self.idx2 = 0
        self.idx3 = 0
        self.lp0 = 0.0
        self.lp1 = 0.0
        self.lp2 = 0.0
        self.lp3 = 0.0
        self.feedback = 0.74
        self.target_feedback = 0.74
        self.damp = 0.34
        self.target_damp = 0.34
        self.wet = 0.24
        self.target_wet = 0.24

    def reset(mut self):
        for i in range(1499):
            self.line0[i] = 0.0
        for i in range(1877):
            self.line1[i] = 0.0
        for i in range(2237):
            self.line2[i] = 0.0
        for i in range(2683):
            self.line3[i] = 0.0
        self.idx0 = 0
        self.idx1 = 0
        self.idx2 = 0
        self.idx3 = 0
        self.lp0 = 0.0
        self.lp1 = 0.0
        self.lp2 = 0.0
        self.lp3 = 0.0
        self.feedback = 0.74
        self.target_feedback = 0.74
        self.damp = 0.34
        self.target_damp = 0.34
        self.wet = 0.24
        self.target_wet = 0.24

    @always_inline
    def process_send(mut self, send_l: Float32, send_r: Float32) -> Tuple[Float32, Float32]:
        var slew = Float32(0.001)
        self.feedback += (self.target_feedback - self.feedback) * slew
        self.damp += (self.target_damp - self.damp) * slew
        self.wet += (self.target_wet - self.wet) * slew

        var sl = send_l if isfinite(send_l) else Float32(0.0)
        var sr = send_r if isfinite(send_r) else Float32(0.0)
        var d0 = self.line0[self.idx0]
        var d1 = self.line1[self.idx1]
        var d2 = self.line2[self.idx2]
        var d3 = self.line3[self.idx3]

        self.lp0 += (d0 - self.lp0) * self.damp
        self.lp1 += (d1 - self.lp1) * self.damp
        self.lp2 += (d2 - self.lp2) * self.damp
        self.lp3 += (d3 - self.lp3) * self.damp

        var half_sum = (self.lp0 + self.lp1 + self.lp2 + self.lp3) * Float32(0.5)
        var fb = self.feedback
        var n0 = sl * Float32(0.5) + (self.lp0 - half_sum) * fb
        var n1 = sr * Float32(0.5) + (self.lp1 - half_sum) * fb
        var n2 = (sl - sr) * Float32(0.35) + (self.lp2 - half_sum) * fb
        var n3 = (sl + sr) * Float32(0.35) + (self.lp3 - half_sum) * fb

        self.line0[self.idx0] = n0 if isfinite(n0) else Float32(0.0)
        self.line1[self.idx1] = n1 if isfinite(n1) else Float32(0.0)
        self.line2[self.idx2] = n2 if isfinite(n2) else Float32(0.0)
        self.line3[self.idx3] = n3 if isfinite(n3) else Float32(0.0)

        self.idx0 += 1
        if self.idx0 >= 1499:
            self.idx0 = 0
        self.idx1 += 1
        if self.idx1 >= 1877:
            self.idx1 = 0
        self.idx2 += 1
        if self.idx2 >= 2237:
            self.idx2 = 0
        self.idx3 += 1
        if self.idx3 >= 2683:
            self.idx3 = 0

        var wl = (d0 + d2 - d3 * Float32(0.35)) * Float32(0.45) * self.wet
        var wr = (d1 - d2 * Float32(0.35) + d3) * Float32(0.45) * self.wet
        return (wl if isfinite(wl) else Float32(0.0), wr if isfinite(wr) else Float32(0.0))


struct WasmQoaStream(Copyable, Movable):
    """Zero-allocation streaming 5:1 QOA decoder matching `QoaStreamCursor`,
    backed by an inline fixed-capacity byte buffer for freestanding WASM execution."""
    var buf: Array[UInt8, WASM_QOA_BUF_BYTES]
    var buf_len: Int
    var valid: Bool
    var playing: Bool
    var looping: Bool
    var gain: Float32
    var channels: Int
    var sample_rate: Int
    var total_frames: Int
    var current_sample_frame: Int
    var frame_end_offset: Int
    var slice_byte_offset: Int
    var frame_samples_remaining: Int
    var slice_cache: Array[Int16, QOA_SLICE_LEN * 2]
    var slice_cache_pos: Int
    var slice_cache_len: Int
    var lms: Array[QoaLms, 2]
    var resample_acc: Float32
    var last_l: Float32
    var last_r: Float32

    def __init__(out self):
        self.buf = Array[UInt8, WASM_QOA_BUF_BYTES](fill=0)
        self.buf_len = 0
        self.valid = False
        self.playing = False
        self.looping = False
        self.gain = 1.0
        self.channels = 0
        self.sample_rate = 48000
        self.total_frames = 0
        self.current_sample_frame = 0
        self.frame_end_offset = 8
        self.slice_byte_offset = 8
        self.frame_samples_remaining = 0
        self.slice_cache = Array[Int16, QOA_SLICE_LEN * 2](fill=0)
        self.slice_cache_pos = 0
        self.slice_cache_len = 0
        self.lms = Array[QoaLms, 2](fill=QoaLms())
        self.resample_acc = 0.0
        self.last_l = 0.0
        self.last_r = 0.0

    def reset(mut self):
        self.buf_len = 0
        self.valid = False
        self.playing = False
        self.looping = False
        self.gain = 1.0
        self.channels = 0
        self.sample_rate = 48000
        self.total_frames = 0
        self.current_sample_frame = 0
        self.frame_end_offset = 8
        self.slice_byte_offset = 8
        self.frame_samples_remaining = 0
        self.slice_cache_pos = 0
        self.slice_cache_len = 0
        self.lms[0] = QoaLms()
        self.lms[1] = QoaLms()
        self.resample_acc = 0.0
        self.last_l = 0.0
        self.last_r = 0.0

    @always_inline
    def _be16_u(self, off: Int) -> Int:
        return (Int(self.buf[off]) << 8) | Int(self.buf[off + 1])

    @always_inline
    def _be16_s(self, off: Int) -> Int:
        var u = self._be16_u(off)
        return u - 65536 if u >= 32768 else u

    @always_inline
    def _be32(self, off: Int) -> UInt32:
        return (
            (UInt32(self.buf[off]) << 24)
            | (UInt32(self.buf[off + 1]) << 16)
            | (UInt32(self.buf[off + 2]) << 8)
            | UInt32(self.buf[off + 3])
        )

    @always_inline
    def _be64(self, off: Int) -> UInt64:
        return (
            (UInt64(self.buf[off]) << 56)
            | (UInt64(self.buf[off + 1]) << 48)
            | (UInt64(self.buf[off + 2]) << 40)
            | (UInt64(self.buf[off + 3]) << 32)
            | (UInt64(self.buf[off + 4]) << 24)
            | (UInt64(self.buf[off + 5]) << 16)
            | (UInt64(self.buf[off + 6]) << 8)
            | UInt64(self.buf[off + 7])
        )

    def _load_frame_header(mut self, byte_off: Int) -> Bool:
        if byte_off + 8 + self.channels * 16 > self.buf_len:
            return False
        var ch = Int(self.buf[byte_off])
        var fsamples = self._be16_u(byte_off + 4)
        var fsize = self._be16_u(byte_off + 6)
        if ch != self.channels or fsamples <= 0 or fsize < 8 + ch * 16 or byte_off + fsize > self.buf_len:
            return False
        var need_slices = (fsamples + QOA_SLICE_LEN - 1) // QOA_SLICE_LEN
        if fsize < 8 + ch * 16 + need_slices * ch * 8:
            return False
        var hp = byte_off + 8
        for c in range(ch):
            self.lms[c].h0 = self._be16_s(hp + 0)
            self.lms[c].h1 = self._be16_s(hp + 2)
            self.lms[c].h2 = self._be16_s(hp + 4)
            self.lms[c].h3 = self._be16_s(hp + 6)
            self.lms[c].w0 = self._be16_s(hp + 8)
            self.lms[c].w1 = self._be16_s(hp + 10)
            self.lms[c].w2 = self._be16_s(hp + 12)
            self.lms[c].w3 = self._be16_s(hp + 14)
            hp += 16
        self.frame_end_offset = byte_off + fsize
        self.slice_byte_offset = hp
        self.frame_samples_remaining = fsamples
        self.slice_cache_pos = 0
        self.slice_cache_len = 0
        return True

    def _decode_one_slice(mut self) -> Bool:
        if self.channels <= 0:
            return False
        if self.frame_samples_remaining <= 0:
            if self.current_sample_frame >= self.total_frames:
                return False
            if not self._load_frame_header(self.slice_byte_offset):
                return False
        var ch = self.channels
        if self.slice_byte_offset + ch * 8 > self.frame_end_offset or self.slice_byte_offset + ch * 8 > self.buf_len:
            return False
        var slice_len = min(QOA_SLICE_LEN, self.frame_samples_remaining)
        var sp = self.slice_byte_offset
        for c in range(ch):
            var slice_bits = self._be64(sp)
            sp += 8
            var sf = Int((slice_bits >> 60) & 0x0F)
            var shift = 57
            for k in range(slice_len):
                var qr = Int((slice_bits >> UInt64(shift)) & 0x07)
                shift -= 3
                var predicted = self.lms[c].predict()
                var dequantized = _w_qoa_dequant(sf, qr)
                var r = _w_clamp_i16(predicted + dequantized)
                self.lms[c].update(r, dequantized)
                self.slice_cache[k * ch + c] = Int16(r)
        self.slice_byte_offset = sp
        self.frame_samples_remaining -= slice_len
        self.slice_cache_pos = 0
        self.slice_cache_len = slice_len
        return True

    def _open_loaded(mut self, gain: Float32, looping: Bool) -> Bool:
        self.valid = False
        self.playing = False
        if self.buf_len < 16 or self._be32(0) != QOA_MAGIC:
            return False
        var total = Int(self._be32(4))
        var ch = Int(self.buf[8])
        var sr = (Int(self.buf[9]) << 16) | (Int(self.buf[10]) << 8) | Int(self.buf[11])
        if total <= 0 or ch < 1 or ch > 2 or sr <= 0:
            return False
        self.channels = ch
        self.sample_rate = sr
        self.total_frames = total
        self.current_sample_frame = 0
        self.gain = _w_clamp(gain, 0.0, 4.0, 1.0)
        self.looping = looping
        self.resample_acc = 0.0
        self.last_l = 0.0
        self.last_r = 0.0
        if not self._load_frame_header(8):
            return False
        self.valid = True
        self.playing = True
        return True

    def feed_ptr(mut self, data_ptr: Int, byte_len: Int, gain: Float32 = 1.0, looping: Bool = False) -> Bool:
        if data_ptr == 0 or byte_len < 16 or byte_len > WASM_QOA_BUF_BYTES:
            return False
        var src = Pointer[UInt8, AnyOrigin[mut=False]](unsafe_from_address=data_ptr)
        for i in range(byte_len):
            self.buf[i] = src[unsafe_offset=i]
        self.buf_len = byte_len
        return self._open_loaded(gain, looping)

    def feed_bytes(mut self, data: List[UInt8], gain: Float32 = 1.0, looping: Bool = False) -> Bool:
        var n = len(data)
        if n < 16 or n > WASM_QOA_BUF_BYTES:
            return False
        for i in range(n):
            self.buf[i] = data[i]
        self.buf_len = n
        return self._open_loaded(gain, looping)

    @always_inline
    def _advance_one_source_frame(mut self) -> Bool:
        if self.current_sample_frame >= self.total_frames:
            if not self.looping:
                self.playing = False
                self.last_l = 0.0
                self.last_r = 0.0
                return False
            self.current_sample_frame = 0
            if not self._load_frame_header(8):
                self.playing = False
                return False
        if self.slice_cache_pos >= self.slice_cache_len:
            if not self._decode_one_slice():
                self.playing = False
                return False
        var base = self.slice_cache_pos * self.channels
        var inv = Float32(1.0 / 32768.0)
        var sl = Float32(self.slice_cache[base]) * inv
        var sr_s = Float32(self.slice_cache[base + 1]) * inv if self.channels > 1 else sl
        self.last_l = sl
        self.last_r = sr_s
        self.slice_cache_pos += 1
        self.current_sample_frame += 1
        return True

    @always_inline
    def next_stereo(mut self, target_sr: Float32) -> Tuple[Float32, Float32]:
        if not self.valid or not self.playing:
            return (Float32(0.0), Float32(0.0))
        var step = Float32(self.sample_rate) / max(Float32(8000.0), target_sr)
        if self.current_sample_frame == 0 and self.slice_cache_pos == 0 and self.slice_cache_len == 0:
            if not self._advance_one_source_frame():
                return (Float32(0.0), Float32(0.0))
        var out_l = self.last_l * self.gain
        var out_r = self.last_r * self.gain
        self.resample_acc += step
        while self.resample_acc >= Float32(1.0) and self.playing:
            self.resample_acc -= Float32(1.0)
            _ = self._advance_one_source_frame()
        return (out_l, out_r)


@always_inline
def _w_foa_dir_gains(dx: Float32, dy: Float32, dz: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    """ACN/SN3D `(W, Y, Z, X)` gains from right-handed Y-up world direction (`+X=right, +Y=up, -Z=fwd`)."""
    var x = dx if isfinite(dx) else Float32(0.0)
    var y = dy if isfinite(dy) else Float32(0.0)
    var z = dz if isfinite(dz) else Float32(-1.0)
    var l2 = x * x + y * y + z * z
    if l2 <= Float32(1e-10):
        return (Float32(1.0), Float32(0.0), Float32(0.0), Float32(1.0))
    var inv = Float32(1.0) / sqrt(l2)
    # Ambisonic SN3D: W=1, Y=left(-ux), Z=up(uy), X=front(-uz)
    return (Float32(1.0), -x * inv, y * inv, -z * inv)


struct WasmFoaSpatializer(Copyable, Movable):
    """Zero-allocation 4-channel ACN/SN3D FOA soundfield rotator & sample-rate-aware ITD/head-shadow binaural decoder."""
    var sample_rate: Float32
    var listener_qx: Float32
    var listener_qy: Float32
    var listener_qz: Float32
    var listener_qw: Float32
    var foa_gain: Float32
    var itd_l: Array[Float32, 64]
    var itd_r: Array[Float32, 64]
    var itd_idx: Int
    var itd_delay_samples: Int
    var shadow_l: CytomicSVF
    var shadow_r: CytomicSVF
    var last_foa_energy: Float32

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.listener_qx = 0.0
        self.listener_qy = 0.0
        self.listener_qz = 0.0
        self.listener_qw = 1.0
        self.foa_gain = 1.0
        self.itd_l = Array[Float32, 64](fill=0.0)
        self.itd_r = Array[Float32, 64](fill=0.0)
        self.itd_idx = 0
        self.itd_delay_samples = max(1, min(48, Int(sr * Float32(0.00045))))
        self.shadow_l = CytomicSVF(2800.0, 0.707, sr)
        self.shadow_r = CytomicSVF(2800.0, 0.707, sr)
        self.last_foa_energy = 0.0

    def reset(mut self, sample_rate: Float32 = 48000.0):
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.listener_qx = 0.0
        self.listener_qy = 0.0
        self.listener_qz = 0.0
        self.listener_qw = 1.0
        self.foa_gain = 1.0
        for i in range(64):
            self.itd_l[i] = 0.0
            self.itd_r[i] = 0.0
        self.itd_idx = 0
        self.itd_delay_samples = max(1, min(48, Int(sr * Float32(0.00045))))
        self.shadow_l = CytomicSVF(2800.0, 0.707, sr)
        self.shadow_r = CytomicSVF(2800.0, 0.707, sr)
        self.last_foa_energy = 0.0

    def set_listener_quat(mut self, qx: Float32, qy: Float32, qz: Float32, qw: Float32):
        var x = qx if isfinite(qx) else Float32(0.0)
        var y = qy if isfinite(qy) else Float32(0.0)
        var z = qz if isfinite(qz) else Float32(0.0)
        var w = qw if isfinite(qw) else Float32(1.0)
        var n2 = x * x + y * y + z * z + w * w
        if n2 <= Float32(1e-10):
            self.listener_qx = 0.0
            self.listener_qy = 0.0
            self.listener_qz = 0.0
            self.listener_qw = 1.0
            return
        var inv = Float32(1.0) / sqrt(n2)
        self.listener_qx = x * inv
        self.listener_qy = y * inv
        self.listener_qz = z * inv
        self.listener_qw = w * inv

    @always_inline
    def rotate_and_decode_stereo(
        mut self, w_ch: Float32, y_ch: Float32, z_ch: Float32, x_ch: Float32
    ) -> Tuple[Float32, Float32]:
        """Rotates ACN/SN3D `(W, Y, Z, X)` by inverse listener quaternion and decodes to binaural
        stereo with sample-rate-aware Woodworth ITD and contralateral CytomicSVF head-shadowing."""
        # Map Ambisonic (Y=left, Z=up, X=front) -> world vector (vx=-Y, vy=Z, vz=-X)
        var vx = -y_ch
        var vy = z_ch
        var vz = -x_ch
        # Rotate by conjugate of listener_q: (-qx, -qy, -qz, qw)
        var qx = -self.listener_qx
        var qy = -self.listener_qy
        var qz = -self.listener_qz
        var qw = self.listener_qw
        var tx = Float32(2.0) * (qy * vz - qz * vy)
        var ty = Float32(2.0) * (qz * vx - qx * vz)
        var tz = Float32(2.0) * (qx * vy - qy * vx)
        var lx = vx + qw * tx + (qy * tz - qz * ty)
        var ly = vy + qw * ty + (qz * tx - qx * tz)
        var lz = vz + qw * tz + (qx * ty - qy * tx)
        # Back to listener-local Ambisonic (Y'=left=-lx, Z'=up=ly, X'=front=-lz)
        var y_loc = -lx
        var z_loc = ly
        var x_loc = -lz
        # Front/back & ipsilateral/contralateral binaural projection
        var l_ipsi = Float32(0.48) * (w_ch + Float32(0.78) * y_loc + Float32(0.32) * x_loc + Float32(0.10) * z_loc)
        var r_ipsi = Float32(0.48) * (w_ch - Float32(0.78) * y_loc + Float32(0.32) * x_loc + Float32(0.10) * z_loc)
        var contra_l = self.shadow_l.process(Float32(0.42) * (w_ch - Float32(0.68) * y_loc + Float32(0.20) * x_loc))
        var contra_r = self.shadow_r.process(Float32(0.42) * (w_ch + Float32(0.68) * y_loc + Float32(0.20) * x_loc))
        var idx = self.itd_idx
        self.itd_l[idx] = contra_l
        self.itd_r[idx] = contra_r
        var tap_opp = (idx - self.itd_delay_samples) & 63
        var out_l = (l_ipsi + self.itd_l[tap_opp] * Float32(0.28)) * self.foa_gain
        var out_r = (r_ipsi + self.itd_r[tap_opp] * Float32(0.28)) * self.foa_gain
        self.itd_idx = (idx + 1) & 63
        return (out_l, out_r)


struct WasmBiomeChannel(Copyable, Movable):
    """Zero-allocation block-rate procedural wind, foliage rustle, and raindrop FOA channel."""
    var wind_speed: Float32
    var rain_intensity: Float32
    var foliage_density: Float32
    var wind_dir_x: Float32
    var wind_dir_z: Float32
    var gust_phase: Float32
    var drop_accum: Float32
    var p0: Float32
    var p1: Float32
    var p2: Float32
    var rain_env: Float32
    var rain_phase: Float32
    var rain_freq: Float32
    var wind_svf: CytomicSVF
    var rustle_svf: CytomicSVF
    var rng_step: Int

    def __init__(out self):
        self.wind_speed = 0.0
        self.rain_intensity = 0.0
        self.foliage_density = 0.5
        self.wind_dir_x = 1.0
        self.wind_dir_z = 0.0
        self.gust_phase = 0.0
        self.drop_accum = 0.0
        self.p0 = 0.0
        self.p1 = 0.0
        self.p2 = 0.0
        self.rain_env = 0.0
        self.rain_phase = 0.0
        self.rain_freq = 1200.0
        self.wind_svf = CytomicSVF(260.0, 1.8, 48000.0)
        self.rustle_svf = CytomicSVF(2200.0, 1.0, 48000.0)
        self.rng_step = 13

    def reset(mut self, sr: Float32):
        self.wind_speed = 0.0
        self.rain_intensity = 0.0
        self.foliage_density = 0.5
        self.wind_dir_x = 1.0
        self.wind_dir_z = 0.0
        self.gust_phase = 0.0
        self.drop_accum = 0.0
        self.p0 = 0.0
        self.p1 = 0.0
        self.p2 = 0.0
        self.rain_env = 0.0
        self.rain_phase = 0.0
        self.rain_freq = 1200.0
        self.wind_svf = CytomicSVF(260.0, 1.8, sr)
        self.rustle_svf = CytomicSVF(2200.0, 1.0, sr)
        self.rng_step = 13

    def update_block(mut self, sr: Float32):
        """Updates SVF filter coefficients ONCE per 128-sample quantum (zero per-sample `tan()`)."""
        if self.wind_speed <= Float32(0.01) and self.rain_intensity <= Float32(0.01):
            return
        self.gust_phase = _w_wrap01(self.gust_phase + Float32(0.28) * Float32(WASM_QUANTUM_FRAMES) / sr)
        var gust = Float32(1.0) + Float32(0.32) * sin(self.gust_phase * DSP_TAU)
        var wnorm = min(Float32(1.0), (self.wind_speed * gust) / Float32(25.0))
        self.wind_svf.set_params(Float32(150.0) + wnorm * Float32(580.0), Float32(1.9), sr)
        self.rustle_svf.set_params(Float32(1500.0) + wnorm * Float32(2400.0), Float32(0.95), sr)

    @always_inline
    def step_foa(mut self, sr: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        if self.wind_speed <= Float32(0.01) and self.rain_intensity <= Float32(0.01):
            return (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        self.rng_step += 1
        var wn = hash_white_noise(self.rng_step * 7 + 31)
        # Compact 3-pole pink noise approximation
        self.p0 = Float32(0.99765) * self.p0 + wn * Float32(0.099046)
        self.p1 = Float32(0.96300) * self.p1 + wn * Float32(0.296516)
        self.p2 = Float32(0.57000) * self.p2 + wn * Float32(1.052691)
        var pink = (self.p0 + self.p1 + self.p2 + wn * Float32(0.1848)) * Float32(0.22)

        var wnorm = min(Float32(1.0), self.wind_speed / Float32(25.0))
        _ = self.wind_svf.process(pink)
        var wind_s = self.wind_svf.bp * (wnorm * Float32(0.65))
        _ = self.rustle_svf.process(wn)
        var rustle_s = self.rustle_svf.bp * (self.foliage_density * (wnorm * Float32(0.32) + self.rain_intensity * Float32(0.18)))

        var rain_s = Float32(0.0)
        if self.rain_intensity > Float32(0.01):
            self.drop_accum += (Float32(6.0) + self.rain_intensity * Float32(36.0)) / sr
            if self.drop_accum >= Float32(1.0):
                self.drop_accum -= Float32(1.0)
                self.rain_env = Float32(0.22) + Float32(0.28) * self.rain_intensity
                self.rain_freq = Float32(850.0) + abs(wn) * Float32(1400.0)
            self.rain_phase = _w_wrap01(self.rain_phase + self.rain_freq / sr)
            var ping = sin(self.rain_phase * DSP_TAU) * self.rain_env
            self.rain_env *= Float32(0.994)
            rain_s = ping + self.rustle_svf.hp * self.rain_intensity * Float32(0.18)

        var wg = _w_foa_dir_gains(self.wind_dir_x, Float32(0.15), self.wind_dir_z)
        var bed = soft_clip_tanh(wind_s + rustle_s)
        var r_c = soft_clip_tanh(rain_s)
        # Wind along wind_dir; rain mostly overhead (+Y -> Z=+1) + diffuse W
        return (
            bed * wg[0] + r_c,
            bed * wg[1],
            bed * wg[2] + r_c * Float32(0.85),
            bed * wg[3],
        )


struct WasmVehicleChannel(Copyable, Movable):
    """Zero-allocation harmonic engine + tire-slip screech + road rumble FOA channel."""
    var rpm: Float32
    var throttle: Float32
    var tire_slip: Float32
    var speed_mps: Float32
    var phase0: Float32
    var phase1: Float32
    var screech_svf: CytomicSVF
    var rumble_lp: Float32
    var rng_step: Int

    def __init__(out self):
        self.rpm = 0.0
        self.throttle = 0.0
        self.tire_slip = 0.0
        self.speed_mps = 0.0
        self.phase0 = 0.0
        self.phase1 = 0.0
        self.screech_svf = CytomicSVF(1600.0, 4.0, 48000.0)
        self.rumble_lp = 0.0
        self.rng_step = 71

    def reset(mut self, sr: Float32):
        self.rpm = 0.0
        self.throttle = 0.0
        self.tire_slip = 0.0
        self.speed_mps = 0.0
        self.phase0 = 0.0
        self.phase1 = 0.0
        self.screech_svf = CytomicSVF(1600.0, 4.0, sr)
        self.rumble_lp = 0.0
        self.rng_step = 71

    def update_block(mut self, sr: Float32):
        if self.tire_slip > Float32(0.05):
            var fc = Float32(1150.0) + min(Float32(1.0), self.tire_slip) * Float32(1100.0)
            self.screech_svf.set_params(fc, Float32(4.2), sr)

    @always_inline
    def step_foa(mut self, sr: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        if self.rpm <= Float32(10.0) and self.tire_slip <= Float32(0.01) and self.speed_mps <= Float32(0.01):
            return (Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0))
        var eng = Float32(0.0)
        if self.rpm > Float32(10.0):
            # 4-cylinder firing frequency: (rpm / 60) * 2
            var f0 = _w_clamp((self.rpm / Float32(60.0)) * Float32(2.0), 18.0, 450.0, 40.0)
            self.phase0 = _w_wrap01(self.phase0 + f0 / sr)
            self.phase1 = _w_wrap01(self.phase1 + (f0 * Float32(2.0)) / sr)
            var fund = sin(self.phase0 * DSP_TAU)
            var harm2 = sin(self.phase1 * DSP_TAU) * Float32(0.55)
            var harm3 = sin(_w_wrap01(self.phase0 * Float32(3.0)) * DSP_TAU) * Float32(0.28)
            var drive = Float32(0.8) + self.throttle * Float32(1.6)
            eng = tube_saturate((fund + harm2 + harm3) * Float32(0.38), drive) * (Float32(0.18) + self.throttle * Float32(0.24))

        self.rng_step += 1
        var wn = hash_white_noise(self.rng_step * 11 + 53)
        var screech = Float32(0.0)
        if self.tire_slip > Float32(0.05):
            _ = self.screech_svf.process(wn)
            screech = self.screech_svf.bp * min(Float32(1.0), self.tire_slip) * Float32(0.32)

        self.rumble_lp += (wn - self.rumble_lp) * Float32(0.04)
        var rumble = self.rumble_lp * min(Float32(1.0), self.speed_mps / Float32(35.0)) * Float32(0.28)
        var s = soft_clip_tanh(eng + screech + rumble)
        # Engine sits slightly forward & below listener (X=+0.85, Z=-0.35)
        return (s, Float32(0.0), s * Float32(-0.35), s * Float32(0.85))


comptime WASM_MAX_CUSTOM_FOLEY: Int = 16
comptime WASM_FOLEY_RECIPE_FLOATS: Int = 40


struct WasmFoleyParams(Copyable, Movable):
    """Full 40-float freestanding `.flfoley` / DDSP material parameter slot inside `WasmAudioEngine`,
    matching `ModalMaterialRecipe.to_wasm_worklet_params_full()` layout."""
    var active: Bool
    var base_freq_hz: Float32
    var base_decay_sec: Float32
    var hardness: Float32
    var ddsp_gain: Float32
    var ddsp_centroid_hz: Float32
    var mode_ratios: Array[Float32, 8]
    var mode_decays_sec: Array[Float32, 8]
    var mode_gains: Array[Float32, 8]
    var scrape_center_hz: Float32
    var scrape_q: Float32
    var scrape_roughness: Float32
    var scrape_gain: Float32
    var noise_attack_sec: Float32
    var noise_decay_sec: Float32
    var noise_bands: Array[Float32, 8]

    def __init__(out self):
        self.active = False
        self.base_freq_hz = 280.0
        self.base_decay_sec = 0.24
        self.hardness = 0.5
        self.ddsp_gain = 0.0
        self.ddsp_centroid_hz = 1800.0
        self.mode_ratios = [
            Float32(1.000), Float32(1.583), Float32(2.241), Float32(2.917),
            Float32(3.762), Float32(4.614), Float32(5.480), Float32(6.390),
        ]
        self.mode_decays_sec = [
            Float32(0.24), Float32(0.18), Float32(0.14), Float32(0.11),
            Float32(0.09), Float32(0.07), Float32(0.055), Float32(0.045),
        ]
        self.mode_gains = [
            Float32(1.00), Float32(0.72), Float32(0.54), Float32(0.38),
            Float32(0.28), Float32(0.18), Float32(0.12), Float32(0.08),
        ]
        self.scrape_center_hz = 1800.0
        self.scrape_q = 2.4
        self.scrape_roughness = 0.4
        self.scrape_gain = 0.0
        self.noise_attack_sec = 0.005
        self.noise_decay_sec = 0.08
        self.noise_bands = Array[Float32, 8](fill=Float32(0.0))

    @staticmethod
    def from_simple(
        base_freq_hz: Float32,
        base_decay_sec: Float32,
        hardness: Float32,
        ddsp_gain: Float32,
        ddsp_centroid_hz: Float32,
    ) -> Self:
        var p = Self()
        p.active = True
        p.base_freq_hz = _w_clamp(base_freq_hz, 40.0, 4800.0, 280.0)
        p.base_decay_sec = _w_clamp(base_decay_sec, 0.02, 4.0, 0.24)
        p.hardness = _w_clamp(hardness, 0.05, 1.0, 0.5)
        p.ddsp_gain = _w_clamp(ddsp_gain, 0.0, 2.0, 0.0)
        p.ddsp_centroid_hz = _w_clamp(ddsp_centroid_hz, 120.0, 12000.0, 1800.0)
        p.scrape_center_hz = p.ddsp_centroid_hz
        p.scrape_gain = p.ddsp_gain
        for i in range(8):
            p.mode_decays_sec[i] = max(Float32(0.015), p.base_decay_sec / (Float32(1.0) + Float32(i) * Float32(0.45)))
            p.noise_bands[i] = p.ddsp_gain * Float32(0.15)
        return p^

    @staticmethod
    def from_ptr_40f(params_ptr: Int) -> Self:
        """Loads all 40 floats matching `ModalMaterialRecipe.to_wasm_worklet_params_full()`."""
        var p = Self()
        var ptr = Pointer[Float32, AnyOrigin[mut=False]](unsafe_from_address=params_ptr)
        p.active = True
        p.base_freq_hz = _w_clamp(ptr[unsafe_offset=0], 40.0, 4800.0, 280.0)
        p.hardness = _w_clamp(ptr[unsafe_offset=1], 0.05, 1.0, 0.75)
        p.scrape_center_hz = _w_clamp(ptr[unsafe_offset=2], 120.0, 12000.0, 2200.0)
        p.scrape_gain = _w_clamp(ptr[unsafe_offset=3], 0.0, 2.0, 0.0)
        p.ddsp_centroid_hz = p.scrape_center_hz
        p.ddsp_gain = p.scrape_gain
        var max_dec = Float32(0.02)
        for i in range(8):
            p.mode_ratios[i] = _w_clamp(ptr[unsafe_offset=4 + i], 0.25, 24.0, Float32(1.0 + Float32(i) * 0.6))
            p.mode_decays_sec[i] = _w_clamp(ptr[unsafe_offset=12 + i], 0.01, 4.0, 0.2)
            p.mode_gains[i] = _w_clamp(ptr[unsafe_offset=20 + i], 0.0, 2.0, 0.5)
            if p.mode_decays_sec[i] > max_dec:
                max_dec = p.mode_decays_sec[i]
        p.base_decay_sec = max_dec
        p.scrape_q = _w_clamp(ptr[unsafe_offset=28], 0.5, 12.0, 2.4)
        p.scrape_roughness = _w_clamp(ptr[unsafe_offset=29], 0.05, 1.0, 0.4)
        p.noise_attack_sec = _w_clamp(ptr[unsafe_offset=30], 0.0005, 0.25, 0.005)
        p.noise_decay_sec = _w_clamp(ptr[unsafe_offset=31], 0.01, 2.0, 0.08)
        for i in range(8):
            p.noise_bands[i] = _w_clamp(ptr[unsafe_offset=32 + i], 0.0, 2.0, 0.0)
        return p^


struct WasmAudioEngine(Copyable, Movable):
    """Freestanding zero-allocation 128-sample Web Audio `AudioWorklet` v2 spatial render kernel."""
    var sample_rate: Float32
    var master_gain: Float32
    var cps: Float32
    var cutoff_hz: Float32
    var resonance: Float32
    var pattern_enabled: Bool
    var pattern_period_cycles: Float32
    var pattern_step_count: Int
    var pattern_steps: Array[WasmPatternStep, WASM_MAX_PATTERN_STEPS]
    var revision_steps: Array[WasmPatternStep, WASM_MAX_PATTERN_STEPS]
    var revision_count: Int
    var revision_delay: Int64
    var revision_period: Float32
    var pattern_origin: Float64
    var voices: Array[WasmSynthVoice, WASM_MAX_VOICES]
    var custom_foley: Array[WasmFoleyParams, WASM_MAX_CUSTOM_FOLEY]
    var reverb: WasmFdnReverb
    var qoa: WasmQoaStream
    var foa: WasmFoaSpatializer
    var biome: WasmBiomeChannel
    var vehicle: WasmVehicleChannel
    var ctrl: Array[Float32, 16]
    var bus_gains: Array[Float32, WASM_NUM_BUSES]
    var bus_mutes: Array[Bool, WASM_NUM_BUSES]
    var swing: Float32
    var portal_openness: Float32
    var sub_svf: CytomicSVF
    var high_svf: CytomicSVF
    var cycle_pos: Float64
    var last_beat_idx: Int
    var quantums_rendered: Int
    var seed_counter: Int
    var kick_env: Float32
    var snare_env: Float32
    var hat_env: Float32
    var beat_pulse: Float32
    var sub_band: Float32
    var mid_band: Float32
    var high_band: Float32
    var rms_level: Float32
    var peak_level: Float32
    var lufs_approx: Float32
    var lufs_integrated: Float32
    var lufs_short_term: Float32
    var lufs_meter: WasmKWeightedLufsMeter
    var active_rt60_sec: Float32
    var tp_hist_l0: Float32
    var tp_hist_l1: Float32
    var tp_hist_l2: Float32
    var tp_hist_r0: Float32
    var tp_hist_r1: Float32
    var tp_hist_r2: Float32
    var bus_peaks: Array[Float32, WASM_NUM_BUSES]
    var bus_rms: Array[Float32, WASM_NUM_BUSES]
    var goertzel_bands: Array[Float32, 8]
    var mono_hann: Array[Float32, WASM_QUANTUM_FRAMES]
    var hann_win: Array[Float32, WASM_QUANTUM_FRAMES]
    var spectral_centroid_hz: Float32
    var true_peak_dbtp: Float32
    var telemetry: Array[Float32, WASM_TELEM_EXT_FLOATS]

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.master_gain = 0.85
        self.cps = 0.5
        self.cutoff_hz = 6500.0
        self.resonance = 0.15
        self.pattern_enabled = False
        self.pattern_period_cycles = 1.0
        self.pattern_step_count = 0
        self.revision_count = 0
        self.revision_delay = -1
        self.revision_period = 1
        self.pattern_origin = 0.0
        self.pattern_steps = Array[WasmPatternStep, WASM_MAX_PATTERN_STEPS](fill=WasmPatternStep())
        self.revision_steps = Array[WasmPatternStep, WASM_MAX_PATTERN_STEPS](fill=WasmPatternStep())
        self.voices = Array[WasmSynthVoice, WASM_MAX_VOICES](fill=WasmSynthVoice())
        self.custom_foley = Array[WasmFoleyParams, WASM_MAX_CUSTOM_FOLEY](fill=WasmFoleyParams())
        self.reverb = WasmFdnReverb()
        self.qoa = WasmQoaStream()
        self.foa = WasmFoaSpatializer(sr)
        self.biome = WasmBiomeChannel()
        self.vehicle = WasmVehicleChannel()
        self.ctrl = Array[Float32, 16](fill=0.0)
        self.bus_gains = Array[Float32, WASM_NUM_BUSES](fill=1.0)
        self.bus_mutes = Array[Bool, WASM_NUM_BUSES](fill=False)
        self.swing = 0.0
        self.portal_openness = 1.0
        self.sub_svf = CytomicSVF(120.0, 0.707, sr)
        self.high_svf = CytomicSVF(2400.0, 0.707, sr)
        self.cycle_pos = 0.0
        self.last_beat_idx = -1
        self.quantums_rendered = 0
        self.seed_counter = 1
        self.kick_env = 0.0
        self.snare_env = 0.0
        self.hat_env = 0.0
        self.beat_pulse = 0.0
        self.sub_band = 0.0
        self.mid_band = 0.0
        self.high_band = 0.0
        self.rms_level = 0.0
        self.peak_level = 0.0
        self.lufs_approx = -100.0
        self.lufs_integrated = -100.0
        self.lufs_short_term = -100.0
        self.lufs_meter = WasmKWeightedLufsMeter(sr)
        self.active_rt60_sec = 0.18
        self.tp_hist_l0 = 0.0
        self.tp_hist_l1 = 0.0
        self.tp_hist_l2 = 0.0
        self.tp_hist_r0 = 0.0
        self.tp_hist_r1 = 0.0
        self.tp_hist_r2 = 0.0
        self.bus_peaks = Array[Float32, WASM_NUM_BUSES](fill=0.0)
        self.bus_rms = Array[Float32, WASM_NUM_BUSES](fill=0.0)
        self.goertzel_bands = Array[Float32, 8](fill=0.0)
        self.mono_hann = Array[Float32, WASM_QUANTUM_FRAMES](fill=0.0)
        self.hann_win = Array[Float32, WASM_QUANTUM_FRAMES](fill=0.0)
        for i in range(WASM_QUANTUM_FRAMES):
            self.hann_win[i] = Float32(0.5) * (
                Float32(1.0) - cos(Float32(2.0 * DSP_PI) * Float32(i) / Float32(WASM_QUANTUM_FRAMES - 1))
            )
        self.spectral_centroid_hz = 0.0
        self.true_peak_dbtp = -100.0
        self.telemetry = Array[Float32, WASM_TELEM_EXT_FLOATS](fill=0.0)
        self.telemetry[WASM_TELEM_LUFS_APPROX] = -100.0
        self.telemetry[WASM_TELEM_TRUE_PEAK_DBTP] = -100.0
        self.telemetry[WASM_TELEM_ACTIVE_RT60_SEC] = 0.18
        self.telemetry[WASM_TELEM_LUFS_INTEGRATED] = -100.0
        self.telemetry[WASM_TELEM_LUFS_SHORT_TERM] = -100.0

    def reset(mut self, sample_rate: Float32 = 48000.0):
        """In-place zero-allocation initializer safe on zeroed WASM linear memory."""
        var sr = _w_clamp(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.master_gain = 0.85
        self.cps = 0.5
        self.cutoff_hz = 6500.0
        self.resonance = 0.15
        self.pattern_enabled = False
        self.pattern_period_cycles = 1.0
        self.pattern_step_count = 0
        self.revision_count = 0
        self.revision_delay = -1
        self.revision_period = 1
        self.pattern_origin = 0.0
        for i in range(WASM_MAX_PATTERN_STEPS):
            self.pattern_steps[i] = WasmPatternStep()
        for i in range(WASM_MAX_VOICES):
            self.voices[i] = WasmSynthVoice()
        # Construct the default recipe once. Otherwise the Wasm optimizer
        # unrolls the loop and emits a full set of constant stores per slot.
        var default_foley = WasmFoleyParams()
        for i in range(WASM_MAX_CUSTOM_FOLEY):
            self.custom_foley[i] = default_foley.copy()
        self.reverb.reset()
        self.qoa.reset()
        self.foa.reset(sr)
        self.biome.reset(sr)
        self.vehicle.reset(sr)
        for i in range(16):
            self.ctrl[i] = 0.0
        for i in range(WASM_NUM_BUSES):
            self.bus_gains[i] = 1.0
            self.bus_mutes[i] = False
            self.bus_peaks[i] = 0.0
            self.bus_rms[i] = 0.0
        self.swing = 0.0
        self.portal_openness = 1.0
        self.sub_svf = CytomicSVF(120.0, 0.707, sr)
        self.high_svf = CytomicSVF(2400.0, 0.707, sr)
        self.cycle_pos = 0.0
        self.last_beat_idx = -1
        self.quantums_rendered = 0
        self.seed_counter = 1
        self.kick_env = 0.0
        self.snare_env = 0.0
        self.hat_env = 0.0
        self.beat_pulse = 0.0
        self.sub_band = 0.0
        self.mid_band = 0.0
        self.high_band = 0.0
        self.rms_level = 0.0
        self.peak_level = 0.0
        self.lufs_approx = -100.0
        self.lufs_integrated = -100.0
        self.lufs_short_term = -100.0
        self.lufs_meter.reset(sr)
        self.active_rt60_sec = 0.18
        self.tp_hist_l0 = 0.0
        self.tp_hist_l1 = 0.0
        self.tp_hist_l2 = 0.0
        self.tp_hist_r0 = 0.0
        self.tp_hist_r1 = 0.0
        self.tp_hist_r2 = 0.0
        for i in range(8):
            self.goertzel_bands[i] = 0.0
        for i in range(WASM_QUANTUM_FRAMES):
            self.mono_hann[i] = 0.0
            self.hann_win[i] = Float32(0.5) * (
                Float32(1.0) - cos(Float32(2.0 * DSP_PI) * Float32(i) / Float32(WASM_QUANTUM_FRAMES - 1))
            )
        self.spectral_centroid_hz = 0.0
        self.true_peak_dbtp = -100.0
        for i in range(WASM_TELEM_EXT_FLOATS):
            self.telemetry[i] = 0.0
        self.telemetry[WASM_TELEM_LUFS_APPROX] = -100.0
        self.telemetry[WASM_TELEM_TRUE_PEAK_DBTP] = -100.0
        self.telemetry[WASM_TELEM_ACTIVE_RT60_SEC] = 0.18
        self.telemetry[WASM_TELEM_LUFS_INTEGRATED] = -100.0
        self.telemetry[WASM_TELEM_LUFS_SHORT_TERM] = -100.0

    def clear_pattern(mut self):
        self.pattern_step_count = 0
        self.pattern_enabled = False
        for i in range(WASM_MAX_PATTERN_STEPS):
            self.pattern_steps[i].active = False

    def add_pattern_step(
        mut self,
        cycle_pos: Float32,
        voice_kind: Int,
        midi_or_hz: Float32 = 60.0,
        velocity: Float32 = 0.85,
        pan: Float32 = 0.0,
        duration_sec: Float32 = 0.25,
    ) -> Int:
        if self.pattern_step_count >= WASM_MAX_PATTERN_STEPS:
            return -1
        var idx = self.pattern_step_count
        self.pattern_steps[idx] = WasmPatternStep(
            True,
            max(Float32(0.0), cycle_pos),
            voice_kind,
            midi_or_hz,
            _w_clamp(velocity, 0.01, 2.0, 0.85),
            _w_clamp(pan, -1.0, 1.0, 0.0),
            _w_clamp(duration_sec, 0.02, 4.0, 0.25),
        )
        self.pattern_step_count += 1
        self.pattern_enabled = True
        return idx

    def load_cycles_triggers(
        mut self, triggers: List[CyclesEventTrigger], period_cycles: Float32 = 1.0
    ) -> Int:
        """Packs `flint.cycles.pattern` onset triggers into the fixed zero-alloc step table."""
        self.clear_pattern()
        self.pattern_period_cycles = max(Float32(0.25), period_cycles) if isfinite(period_cycles) else Float32(1.0)
        var added = 0
        for i in range(len(triggers)):
            if added >= WASM_MAX_PATTERN_STEPS:
                break
            ref tr = triggers[i]
            var vk = wasm_voice_kind_from_name(tr.sound)
            var midi = Float32(60.0) + tr.note
            var dur_s = Float32(tr.duration_cycles) / max(Float32(0.05), self.cps)
            if self.add_pattern_step(
                Float32(tr.cycle_pos),
                vk,
                midi,
                tr.gain,
                tr.pan * Float32(2.0) - Float32(1.0),
                dur_s,
            ) >= 0:
                added += 1
        return added

    def note_on(
        mut self,
        voice_kind: Int,
        midi_or_hz: Float32 = 60.0,
        velocity: Float32 = 0.85,
        pan: Float32 = 0.0,
        duration_sec: Float32 = 0.3,
    ) -> Int:
        var slot = -1
        var oldest_t = -1
        var oldest_slot = 0
        for i in range(WASM_MAX_VOICES):
            if not self.voices[i].active:
                slot = i
                break
            if self.voices[i].t > oldest_t:
                oldest_t = self.voices[i].t
                oldest_slot = i
        if slot < 0:
            slot = oldest_slot

        var cut_mod = self.cutoff_hz * max(Float32(0.15), Float32(1.0) + self.ctrl[0] * Float32(1.2))
        self.seed_counter += 1
        self.voices[slot].trigger(
            voice_kind,
            midi_or_hz,
            velocity,
            pan,
            duration_sec,
            self.sample_rate,
            cut_mod,
            self.resonance,
            self.seed_counter * 101 + slot * 17,
        )
        var v_env = min(Float32(1.0), max(Float32(0.0), velocity))
        if voice_kind == WASM_VOICE_BD:
            self.kick_env = max(self.kick_env, v_env)
        elif voice_kind == WASM_VOICE_SN or voice_kind == WASM_VOICE_CP:
            self.snare_env = max(self.snare_env, v_env)
        elif voice_kind == WASM_VOICE_HH or voice_kind == WASM_VOICE_OH:
            self.hat_env = max(self.hat_env, v_env)
        return slot

    def note_on_bus(
        mut self,
        voice_kind: Int,
        midi_or_hz: Float32 = 60.0,
        velocity: Float32 = 0.85,
        pan: Float32 = 0.0,
        duration_sec: Float32 = 0.3,
        bus_id: Int = WASM_BUS_VOICE,
    ) -> Int:
        """Triggers a voice routed explicitly to `bus_id` (e.g. `WASM_BUS_VOICE`, `WASM_BUS_SFX`, `WASM_BUS_UI`)."""
        var slot = self.note_on(voice_kind, midi_or_hz, velocity, pan, duration_sec)
        if slot >= 0 and slot < WASM_MAX_VOICES and bus_id >= 0 and bus_id < WASM_NUM_BUSES:
            self.voices[slot].bus_id = bus_id
        return slot

    def note_on_foley_recipe(
        mut self,
        foley_slot: Int,
        pitch_scale: Float32 = 1.0,
        velocity: Float32 = 0.85,
        pan: Float32 = 0.0,
    ) -> Int:
        """Triggers a full 40-float custom foley recipe slot (`0..15`) on an available `WasmSynthVoice`."""
        if foley_slot < 0 or foley_slot >= WASM_MAX_CUSTOM_FOLEY or not self.custom_foley[foley_slot].active:
            return -1
        var slot = -1
        var oldest_t = -1
        var oldest_slot = 0
        for i in range(WASM_MAX_VOICES):
            if not self.voices[i].active:
                slot = i
                break
            if self.voices[i].t > oldest_t:
                oldest_t = self.voices[i].t
                oldest_slot = i
        if slot < 0:
            slot = oldest_slot
        self.seed_counter += 1
        var rec = self.custom_foley[foley_slot].copy()
        self.voices[slot].trigger_foley_recipe(
            rec,
            pitch_scale,
            velocity,
            pan,
            self.sample_rate,
            self.seed_counter * 101 + slot * 17,
        )
        return slot

    def set_param(mut self, param_id: Int, value: Float32) -> Bool:
        if not isfinite(value):
            return False
        if param_id == WASM_PARAM_MASTER_GAIN:
            self.master_gain = _w_clamp(value, 0.0, 2.0, 0.85)
            return True
        if param_id == WASM_PARAM_CPS:
            self.cps = _w_clamp(value, 0.05, 16.0, 0.5)
            return True
        if param_id == WASM_PARAM_CUTOFF_HZ:
            self.cutoff_hz = _w_clamp(value, 60.0, self.sample_rate * Float32(0.45), 6500.0)
            return True
        if param_id == WASM_PARAM_RESONANCE:
            self.resonance = _w_clamp(value, 0.0, 0.98, 0.15)
            return True
        if param_id == WASM_PARAM_REVERB_WET:
            self.reverb.target_wet = _w_clamp(value, 0.0, 1.5, 0.24)
            return True
        if param_id == WASM_PARAM_REVERB_FEEDBACK:
            self.reverb.target_feedback = _w_clamp(value, 0.1, 0.93, 0.74)
            return True
        if param_id == WASM_PARAM_REVERB_DAMP:
            self.reverb.target_damp = _w_clamp(value, 0.05, 0.95, 0.34)
            return True
        if param_id == WASM_PARAM_PATTERN_ENABLED:
            self.pattern_enabled = value > Float32(0.5)
            return True
        if param_id == WASM_PARAM_QOA_GAIN:
            self.qoa.gain = _w_clamp(value, 0.0, 4.0, 1.0)
            return True
        if param_id == WASM_PARAM_WIND_SPEED:
            self.biome.wind_speed = _w_clamp(value, 0.0, 40.0, 0.0)
            return True
        if param_id == WASM_PARAM_RAIN_INTENSITY:
            self.biome.rain_intensity = _w_clamp(value, 0.0, 1.0, 0.0)
            return True
        if param_id == WASM_PARAM_FOLIAGE_DENSITY:
            self.biome.foliage_density = _w_clamp(value, 0.0, 1.0, 0.5)
            return True
        if param_id == WASM_PARAM_VEHICLE_RPM:
            self.vehicle.rpm = _w_clamp(value, 0.0, 12000.0, 0.0)
            return True
        if param_id == WASM_PARAM_VEHICLE_THROTTLE:
            self.vehicle.throttle = _w_clamp(value, 0.0, 1.0, 0.0)
            return True
        if param_id == WASM_PARAM_VEHICLE_SLIP:
            self.vehicle.tire_slip = _w_clamp(value, 0.0, 2.0, 0.0)
            return True
        if param_id == WASM_PARAM_FOA_GAIN:
            self.foa.foa_gain = _w_clamp(value, 0.0, 2.0, 1.0)
            return True
        if param_id >= WASM_PARAM_CTRL_BASE and param_id < WASM_PARAM_CTRL_BASE + 16:
            self.ctrl[param_id - WASM_PARAM_CTRL_BASE] = _w_clamp(value, -4.0, 4.0, 0.0)
            return True
        if param_id >= WASM_PARAM_BUS_GAIN_BASE and param_id < WASM_PARAM_BUS_GAIN_BASE + WASM_NUM_BUSES:
            self.bus_gains[param_id - WASM_PARAM_BUS_GAIN_BASE] = _w_clamp(value, 0.0, 2.0, 1.0)
            return True
        if param_id == WASM_PARAM_SWING:
            self.swing = _w_clamp(value, 0.0, 0.5, 0.0)
            return True
        if param_id == WASM_PARAM_PORTAL_OPENNESS:
            self.portal_openness = _w_clamp(value, 0.0, 1.0, 1.0)
            return True
        return False

    def set_bus(mut self, bus_id: Int, gain: Float32, muted: Bool = False) -> Bool:
        if bus_id < 0 or bus_id >= WASM_NUM_BUSES:
            return False
        self.bus_gains[bus_id] = _w_clamp(gain, 0.0, 2.0, 1.0)
        self.bus_mutes[bus_id] = muted
        return True

    @always_inline
    def _effective_bus_gain(self, bus_id: Int) -> Float32:
        if bus_id < 0 or bus_id >= WASM_NUM_BUSES:
            return Float32(1.0)
        if self.bus_mutes[bus_id]:
            return Float32(0.0)
        return self.bus_gains[bus_id]

    def _trigger_pattern_window(mut self, cyc0: Float64, cyc1: Float64):
        if not self.pattern_enabled or self.pattern_step_count <= 0:
            return
        var period = Float64(max(Float32(0.25), self.pattern_period_cycles))
        var p0 = cyc0 - floor(cyc0 / period) * period
        var p1 = cyc1 - floor(cyc1 / period) * period
        var wraps = (cyc1 - cyc0) >= period or p1 < p0
        for i in range(self.pattern_step_count):
            ref st = self.pattern_steps[i]
            if not st.active:
                continue
            var sp = Float64(st.cycle_pos)
            var hit = (sp >= p0 and sp < p1) if not wraps else (sp >= p0 or sp < p1)
            if hit:
                _ = self.note_on(
                    st.voice_kind, st.midi_or_hz, st.velocity, st.pan, st.duration_sec
                )

    def render_128_ptr(mut self, out_l_ptr: Int, out_r_ptr: Int) -> Int:
        """Zero-allocation 128-sample Web Audio quantum render directly into raw float buffers."""
        if out_l_ptr == 0 or out_r_ptr == 0:
            return 0
        var out_l = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_l_ptr)
        var out_r = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_r_ptr)

        var dt_cycles = Float64(WASM_QUANTUM_FRAMES) * Float64(self.cps) / Float64(self.sample_rate)
        var cyc_start = self.cycle_pos
        var cyc_end = cyc_start + dt_cycles
        var cycle_per_sample = Float64(self.cps) / Float64(self.sample_rate)
        self.cycle_pos = cyc_end

        var sr = self.sample_rate
        # Update biome & vehicle SVF filters ONCE per 128-sample quantum (zero per-sample tan)
        self.biome.update_block(sr)
        self.vehicle.update_block(sr)
        var foa_energy_acc = Float32(0.0)
        var sub_sq = Float32(0.0)
        var mid_sq = Float32(0.0)
        var high_sq = Float32(0.0)
        var rms_sq = Float32(0.0)
        var pk = Float32(0.0)
        var pk_4x = Float32(0.0)
        var q_bus_pk = Array[Float32, WASM_NUM_BUSES](fill=Float32(0.0))
        var q_bus_sq = Array[Float32, WASM_NUM_BUSES](fill=Float32(0.0))

        var g_master = self._effective_bus_gain(WASM_BUS_MASTER) * self.master_gain
        var g_sfx = self._effective_bus_gain(WASM_BUS_SFX)
        var g_music = self._effective_bus_gain(WASM_BUS_MUSIC)
        var g_voice = self._effective_bus_gain(WASM_BUS_VOICE)
        var g_ambient = self._effective_bus_gain(WASM_BUS_AMBIENT)
        var g_ui = self._effective_bus_gain(WASM_BUS_UI)
        var portal_scale = Float32(0.25) + Float32(0.75) * self.portal_openness

        for f in range(WASM_QUANTUM_FRAMES):
            var begin = cyc_start + Float64(f) * cycle_per_sample
            if self.revision_delay == 0:
                self.pattern_step_count = self.revision_count
                self.pattern_period_cycles = self.revision_period
                self.pattern_enabled = self.revision_count > 0
                for i in range(self.revision_count):
                    self.pattern_steps[i] = self.revision_steps[i]
                self.pattern_origin = begin
                self.revision_delay = -1
            elif self.revision_delay > 0:
                self.revision_delay -= 1
            self._trigger_pattern_window(begin - self.pattern_origin, (cyc_start + Float64(f + 1) * cycle_per_sample) - self.pattern_origin)
            var mix_l = Float32(0.0)
            var mix_r = Float32(0.0)
            var rev_l = Float32(0.0)
            var rev_r = Float32(0.0)
            var foa_w = Float32(0.0)
            var foa_y = Float32(0.0)
            var foa_z = Float32(0.0)
            var foa_x = Float32(0.0)
            var sfx_sum = Float32(0.0)
            var mus_sum = Float32(0.0)
            var vox_sum = Float32(0.0)
            var ui_sum = Float32(0.0)

            for vi in range(WASM_MAX_VOICES):
                if self.voices[vi].active:
                    var s = self.voices[vi].step(sr)
                    var v_bus = self.voices[vi].bus_id
                    if v_bus < 0 or v_bus >= WASM_NUM_BUSES:
                        if self.voices[vi].is_spatial or self.voices[vi].kind == WASM_VOICE_MODAL:
                            v_bus = WASM_BUS_SFX
                        elif self.voices[vi].kind == WASM_VOICE_VOICE:
                            v_bus = WASM_BUS_VOICE
                        elif self.voices[vi].kind == WASM_VOICE_BELL:
                            v_bus = WASM_BUS_UI
                        else:
                            v_bus = WASM_BUS_MUSIC
                    var v_bus_g = g_music
                    if v_bus == WASM_BUS_SFX:
                        v_bus_g = g_sfx
                    elif v_bus == WASM_BUS_VOICE:
                        v_bus_g = g_voice
                    elif v_bus == WASM_BUS_AMBIENT:
                        v_bus_g = g_ambient
                    elif v_bus == WASM_BUS_UI:
                        v_bus_g = g_ui
                    s *= v_bus_g
                    if v_bus == WASM_BUS_SFX:
                        sfx_sum += s
                    elif v_bus == WASM_BUS_VOICE:
                        vox_sum += s
                    elif v_bus == WASM_BUS_UI:
                        ui_sum += s
                    else:
                        mus_sum += s
                    if self.voices[vi].is_spatial:
                        var sp_s = s * portal_scale
                        foa_w += sp_s * self.voices[vi].foa_w
                        foa_y += sp_s * self.voices[vi].foa_y
                        foa_z += sp_s * self.voices[vi].foa_z
                        foa_x += sp_s * self.voices[vi].foa_x
                        var rs = self.voices[vi].room_send
                        rev_l += sp_s * rs * Float32(0.707)
                        rev_r += sp_s * rs * Float32(0.707)
                    else:
                        var vl = s * self.voices[vi].gain_l
                        var vr = s * self.voices[vi].gain_r
                        mix_l += vl
                        mix_r += vr
                        var rs = self.voices[vi].room_send
                        rev_l += vl * rs
                        rev_r += vr * rs

            var b_foa = self.biome.step_foa(sr)
            var bw = b_foa[0] * g_ambient
            foa_w += bw
            foa_y += b_foa[1] * g_ambient
            foa_z += b_foa[2] * g_ambient
            foa_x += b_foa[3] * g_ambient
            q_bus_pk[WASM_BUS_AMBIENT] = max(q_bus_pk[WASM_BUS_AMBIENT], min(Float32(1.0), abs(bw)))
            q_bus_sq[WASM_BUS_AMBIENT] += bw * bw

            var v_foa = self.vehicle.step_foa(sr)
            var vw = v_foa[0] * g_sfx
            foa_w += vw
            foa_y += v_foa[1] * g_sfx
            foa_z += v_foa[2] * g_sfx
            foa_x += v_foa[3] * g_sfx
            sfx_sum += vw

            var f_e = foa_w * foa_w + foa_y * foa_y + foa_z * foa_z + foa_x * foa_x
            if f_e > Float32(1e-12):
                foa_energy_acc += f_e
                var foa_st = self.foa.rotate_and_decode_stereo(foa_w, foa_y, foa_z, foa_x)
                mix_l += foa_st[0]
                mix_r += foa_st[1]
                rev_l += foa_st[0] * Float32(0.16)
                rev_r += foa_st[1] * Float32(0.16)

            if self.qoa.playing:
                var qs = self.qoa.next_stereo(sr)
                var ql = qs[0] * g_music
                var qr = qs[1] * g_music
                mix_l += ql
                mix_r += qr
                rev_l += ql * Float32(0.12)
                rev_r += qr * Float32(0.12)
                mus_sum += (ql + qr) * Float32(0.5)

            q_bus_pk[WASM_BUS_SFX] = max(q_bus_pk[WASM_BUS_SFX], min(Float32(1.0), abs(sfx_sum)))
            q_bus_pk[WASM_BUS_MUSIC] = max(q_bus_pk[WASM_BUS_MUSIC], min(Float32(1.0), abs(mus_sum)))
            q_bus_pk[WASM_BUS_VOICE] = max(q_bus_pk[WASM_BUS_VOICE], min(Float32(1.0), abs(vox_sum)))
            q_bus_pk[WASM_BUS_UI] = max(q_bus_pk[WASM_BUS_UI], min(Float32(1.0), abs(ui_sum)))
            q_bus_sq[WASM_BUS_SFX] += sfx_sum * sfx_sum
            q_bus_sq[WASM_BUS_MUSIC] += mus_sum * mus_sum
            q_bus_sq[WASM_BUS_VOICE] += vox_sum * vox_sum
            q_bus_sq[WASM_BUS_UI] += ui_sum * ui_sum

            var wet = self.reverb.process_send(rev_l, rev_r)
            var fl = soft_clip_tanh((mix_l + wet[0]) * g_master)
            var fr = soft_clip_tanh((mix_r + wet[1]) * g_master)
            if not isfinite(fl):
                fl = Float32(0.0)
            if not isfinite(fr):
                fr = Float32(0.0)
            out_l[unsafe_offset=f] = fl
            out_r[unsafe_offset=f] = fr
            self.lufs_meter.process_frame(fl, fr)
            q_bus_sq[WASM_BUS_MASTER] += Float32(0.5) * (fl * fl + fr * fr)

            # 4x cubic Hermite inter-sample true-peak detector (BS.1770 dBTP)
            var a = max(abs(fl), abs(fr))
            if a > pk:
                pk = a
            var tp_s = a
            var c0_l = self.tp_hist_l1
            var c1_l = Float32(0.5) * (self.tp_hist_l2 - self.tp_hist_l0)
            var c2_l = self.tp_hist_l0 - Float32(2.5) * self.tp_hist_l1 + Float32(2.0) * self.tp_hist_l2 - Float32(0.5) * fl
            var c3_l = Float32(0.5) * (fl - self.tp_hist_l0) + Float32(1.5) * (self.tp_hist_l1 - self.tp_hist_l2)
            var c0_r = self.tp_hist_r1
            var c1_r = Float32(0.5) * (self.tp_hist_r2 - self.tp_hist_r0)
            var c2_r = self.tp_hist_r0 - Float32(2.5) * self.tp_hist_r1 + Float32(2.0) * self.tp_hist_r2 - Float32(0.5) * fr
            var c3_r = Float32(0.5) * (fr - self.tp_hist_r0) + Float32(1.5) * (self.tp_hist_r1 - self.tp_hist_r2)
            for sub in range(1, 4):
                var t = Float32(sub) * Float32(0.25)
                var vl_s = abs(((c3_l * t + c2_l) * t + c1_l) * t + c0_l)
                var vr_s = abs(((c3_r * t + c2_r) * t + c1_r) * t + c0_r)
                tp_s = max(tp_s, max(vl_s, vr_s))
            if tp_s > pk_4x:
                pk_4x = tp_s
            self.tp_hist_l0 = self.tp_hist_l1
            self.tp_hist_l1 = self.tp_hist_l2
            self.tp_hist_l2 = fl
            self.tp_hist_r0 = self.tp_hist_r1
            self.tp_hist_r1 = self.tp_hist_r2
            self.tp_hist_r2 = fr

            var mono = (fl + fr) * Float32(0.5)
            self.mono_hann[f] = mono * self.hann_win[f]
            var sub_s = self.sub_svf.process(mono)
            var rem = mono - sub_s
            _ = self.high_svf.process(rem)
            var mid_s = self.high_svf.lp
            var high_s = self.high_svf.hp
            sub_sq += sub_s * sub_s
            mid_sq += mid_s * mid_s
            high_sq += high_s * high_s
            rms_sq += Float32(0.5) * (fl * fl + fr * fr)

        # Pure-Mojo 8-band Hann-windowed Goertzel spectrum + spectral centroid (zero alloc)
        var band_freqs: Array[Float32, 8] = [
            Float32(60.0), Float32(125.0), Float32(250.0), Float32(500.0),
            Float32(1000.0), Float32(2000.0), Float32(4000.0), Float32(8000.0),
        ]
        var cent_num = Float32(0.0)
        var cent_den = Float32(0.0)
        for bi in range(8):
            var freq = band_freqs[bi]
            var omega = Float32(2.0 * DSP_PI) * freq / sr
            var coeff = Float32(2.0) * cos(omega)
            var s1 = Float32(0.0)
            var s2 = Float32(0.0)
            for i in range(WASM_QUANTUM_FRAMES):
                var s0 = self.mono_hann[i] + coeff * s1 - s2
                s2 = s1
                s1 = s0
            var power = max(Float32(0.0), s1 * s1 + s2 * s2 - coeff * s1 * s2)
            var energy = min(Float32(1.0), sqrt(power) * Float32(2.0 / Float64(WASM_QUANTUM_FRAMES)))
            self.goertzel_bands[bi] = max(energy, self.goertzel_bands[bi] * Float32(0.72))
            cent_num += freq * self.goertzel_bands[bi]
            cent_den += self.goertzel_bands[bi]
        self.spectral_centroid_hz = cent_num / cent_den if cent_den > Float32(1.0e-6) else Float32(0.0)
        self.true_peak_dbtp = (
            max(Float32(-100.0), Float32(20.0 * log10(Float64(pk_4x))))
            if pk_4x > Float32(1.0e-5)
            else Float32(-100.0)
        )
        var inv = Float32(1.0 / Float64(WASM_QUANTUM_FRAMES))
        q_bus_pk[WASM_BUS_MASTER] = min(Float32(1.0), pk_4x)
        for bi in range(WASM_NUM_BUSES):
            self.bus_peaks[bi] = max(q_bus_pk[bi], self.bus_peaks[bi] * Float32(0.72))
            var b_rms = sqrt(max(Float32(0.0), q_bus_sq[bi] * inv))
            self.bus_rms[bi] = self.bus_rms[bi] * Float32(0.6) + b_rms * Float32(0.4)

        # Update telemetry snapshot (zero alloc)
        self.foa.last_foa_energy = foa_energy_acc * inv
        var dt_sec = Float32(WASM_QUANTUM_FRAMES) / sr
        var decay_fast = exp(-dt_sec * Float32(9.5))
        var decay_med = exp(-dt_sec * Float32(6.5))
        self.kick_env *= decay_med
        self.snare_env *= decay_fast
        self.hat_env *= exp(-dt_sec * Float32(15.0))
        self.beat_pulse *= decay_fast

        var beat_f = self.cycle_pos * 4.0
        var beat_i = Int(floor(beat_f))
        if beat_i != self.last_beat_idx:
            self.last_beat_idx = beat_i
            self.beat_pulse = Float32(1.0)

        var q_sub = sqrt(max(Float32(0.0), sub_sq * inv))
        var q_mid = sqrt(max(Float32(0.0), mid_sq * inv))
        var q_high = sqrt(max(Float32(0.0), high_sq * inv))
        var q_rms = sqrt(max(Float32(0.0), rms_sq * inv))
        self.sub_band = max(q_sub, self.sub_band * Float32(0.75) + q_sub * Float32(0.25))
        self.mid_band = max(q_mid, self.mid_band * Float32(0.75) + q_mid * Float32(0.25))
        self.high_band = max(q_high, self.high_band * Float32(0.75) + q_high * Float32(0.25))
        self.rms_level = self.rms_level * Float32(0.6) + q_rms * Float32(0.4)
        self.peak_level = max(pk, self.peak_level * Float32(0.72))
        self.lufs_approx = self.lufs_meter.momentary_lufs()
        self.lufs_integrated = self.lufs_meter.integrated_lufs()
        self.lufs_short_term = self.lufs_meter.short_term_lufs()

        var active_v = 0
        for vi in range(WASM_MAX_VOICES):
            if self.voices[vi].active:
                active_v += 1

        self.quantums_rendered += 1
        var cyc_floor = floor(self.cycle_pos)
        self.telemetry[WASM_TELEM_BPM_PHASE] = Float32(beat_f - floor(beat_f))
        self.telemetry[WASM_TELEM_CYCLE_PHASE] = Float32(self.cycle_pos - cyc_floor)
        self.telemetry[WASM_TELEM_BEAT_PULSE] = self.beat_pulse
        self.telemetry[WASM_TELEM_BAR_INDEX] = Float32(cyc_floor)
        self.telemetry[WASM_TELEM_KICK_ENV] = self.kick_env
        self.telemetry[WASM_TELEM_SNARE_ENV] = self.snare_env
        self.telemetry[WASM_TELEM_HAT_ENV] = self.hat_env
        self.telemetry[WASM_TELEM_SUB_BAND] = self.sub_band
        self.telemetry[WASM_TELEM_MID_BAND] = self.mid_band
        self.telemetry[WASM_TELEM_HIGH_BAND] = self.high_band
        self.telemetry[WASM_TELEM_RMS] = self.rms_level
        self.telemetry[WASM_TELEM_PEAK] = self.peak_level
        self.telemetry[WASM_TELEM_LUFS_APPROX] = self.lufs_approx
        self.telemetry[WASM_TELEM_ACTIVE_VOICES] = Float32(active_v)
        self.telemetry[WASM_TELEM_QOA_PLAYING] = Float32(1.0) if self.qoa.playing else Float32(0.0)
        self.telemetry[WASM_TELEM_QUANTUMS] = Float32(self.quantums_rendered)
        for bi in range(8):
            self.telemetry[WASM_TELEM_BAND_0 + bi] = self.goertzel_bands[bi]
        for bi in range(WASM_NUM_BUSES):
            self.telemetry[WASM_TELEM_BUS_PEAK_0 + bi] = self.bus_peaks[bi]
            self.telemetry[WASM_TELEM_BUS_RMS_0 + bi] = self.bus_rms[bi]
        self.telemetry[WASM_TELEM_SPECTRAL_CENTROID_HZ] = self.spectral_centroid_hz
        self.telemetry[WASM_TELEM_TRUE_PEAK_DBTP] = self.true_peak_dbtp
        self.telemetry[WASM_TELEM_ACTIVE_RT60_SEC] = self.active_rt60_sec
        self.telemetry[WASM_TELEM_LUFS_INTEGRATED] = self.lufs_integrated
        self.telemetry[WASM_TELEM_LUFS_SHORT_TERM] = self.lufs_short_term
        return WASM_QUANTUM_FRAMES

    def render_128(mut self, mut out_l: List[Float32], mut out_r: List[Float32]) -> Int:
        """Convenience Mojo wrapper rendering one 128-sample quantum into `List[Float32]` buffers."""
        if len(out_l) < WASM_QUANTUM_FRAMES:
            out_l.resize(WASM_QUANTUM_FRAMES, 0.0)
        if len(out_r) < WASM_QUANTUM_FRAMES:
            out_r.resize(WASM_QUANTUM_FRAMES, 0.0)
        return self.render_128_ptr(Int(out_l.unsafe_ptr()), Int(out_r.unsafe_ptr()))


# ==============================================================================
# C-ABI WASM AudioWorklet Exports (Zero Allocation, Freestanding)
# ==============================================================================

@export("flint_audio_engine_size")
def flint_audio_engine_size() abi("C") -> Int32:
    """Returns exact byte size of `WasmAudioEngine` for WASM linear-memory placement."""
    return Int32(size_of[WasmAudioEngine]())


@export("flint_audio_init")
def flint_audio_init(engine_ptr: Int, sample_rate: Float32) abi("C") -> Int32:
    """Initializes a `WasmAudioEngine` in-place at `engine_ptr`."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.reset(sample_rate)
    return Int32(0)


@export("flint_audio_render_128")
def flint_audio_render_128(engine_ptr: Int, out_l_ptr: Int, out_r_ptr: Int) abi("C") -> Int32:
    """Renders exactly 128 stereo frames into `out_l_ptr` and `out_r_ptr`."""
    if engine_ptr == 0 or out_l_ptr == 0 or out_r_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(eng.render_128_ptr(out_l_ptr, out_r_ptr))


@export("flint_audio_note_on")
def flint_audio_note_on(
    engine_ptr: Int,
    voice_kind: Int32,
    midi_or_hz: Float32,
    velocity: Float32,
    pan: Float32,
    duration_sec: Float32,
) abi("C") -> Int32:
    """Triggers a synth, drum, or modal voice in `WasmAudioEngine`."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(eng.note_on(Int(voice_kind), midi_or_hz, velocity, pan, duration_sec))


@export("flint_audio_set_param")
def flint_audio_set_param(engine_ptr: Int, param_id: Int32, value: Float32) abi("C") -> Int32:
    """Updates a live audio or `Cycles` control parameter."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(0) if eng.set_param(Int(param_id), value) else Int32(-2)


@export("flint_audio_feed_qoa")
def flint_audio_feed_qoa(
    engine_ptr: Int, data_ptr: Int, byte_len: Int32, gain: Float32, looping: Int32
) abi("C") -> Int32:
    """Loads a 5:1 compressed QOA stream into `WasmAudioEngine` for zero-alloc streaming decode."""
    if engine_ptr == 0 or data_ptr == 0 or byte_len < 16:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    var ok = eng.qoa.feed_ptr(data_ptr, Int(byte_len), gain, looping != 0)
    return Int32(0) if ok else Int32(-2)


@export("flint_audio_note_on_bus")
def flint_audio_note_on_bus(
    engine_ptr: Int,
    voice_kind: Int32,
    midi_or_hz: Float32,
    velocity: Float32,
    pan: Float32,
    duration_sec: Float32,
    bus_id: Int32,
) abi("C") -> Int32:
    """Triggers a voice routed explicitly to `bus_id` (e.g. `WASM_BUS_VOICE`) in `WasmAudioEngine`."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(eng.note_on_bus(Int(voice_kind), midi_or_hz, velocity, pan, duration_sec, Int(bus_id)))


@export("flint_audio_get_telemetry")
def flint_audio_get_telemetry(
    engine_ptr: Int, out_telem_ptr: Int, max_floats: Int32
) abi("C") -> Int32:
    """Copies up to `WASM_TELEM_EXT_FLOATS` (41) real-time telemetry floats into `out_telem_ptr`:
    `[0..31]` base beat-sync/8-band/6-bus peaks/centroid/dBTP/K-weighted momentary LUFS,
    `[32]` Sabine `active_rt60_sec`, `[33..38]` true per-bus linear RMS,
    `[39]` ITU-R BS.1770-4 K-weighted integrated LUFS, `[40]` 3s short-term LUFS (`#063`)."""
    if engine_ptr == 0 or out_telem_ptr == 0 or max_floats <= 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, AnyOrigin[mut=False]](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_telem_ptr)
    var count = min(WASM_TELEM_EXT_FLOATS, Int(max_floats))
    for i in range(count):
        dst[unsafe_offset=i] = eng.telemetry[i]
    return Int32(count)


@export("flint_audio_get_rt60")
def flint_audio_get_rt60(engine_ptr: Int) abi("C") -> Float32:
    """Returns the current Sabine `active_rt60_sec` estimate from `WasmAudioEngine`."""
    if engine_ptr == 0:
        return Float32(0.18)
    ref eng = Pointer[WasmAudioEngine, AnyOrigin[mut=False]](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return eng.active_rt60_sec


@export("flint_audio_clear_pattern")
def flint_audio_clear_pattern(engine_ptr: Int, period_cycles: Float32) abi("C") -> Int32:
    """Clears the zero-alloc Cycles pattern step table and sets its loop period in cycles."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.clear_pattern()
    if isfinite(period_cycles) and period_cycles >= Float32(0.25):
        eng.pattern_period_cycles = period_cycles
    else:
        eng.pattern_period_cycles = Float32(1.0)
    return Int32(0)


@export("flint_audio_add_step")
def flint_audio_add_step(
    engine_ptr: Int,
    cycle_pos: Float32,
    voice_kind: Int32,
    midi_or_hz: Float32,
    velocity: Float32,
    pan: Float32,
    duration_sec: Float32,
) abi("C") -> Int32:
    """Appends one freestanding Cycles pattern step without allocating `List`/`String`."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(
        eng.add_pattern_step(
            cycle_pos,
            Int(voice_kind),
            midi_or_hz,
            velocity,
            pan,
            duration_sec,
        )
    )


@export("flint_audio_foley_hit")
def flint_audio_foley_hit(
    engine_ptr: Int,
    material_id: Int32,
    impulse: Float32,
    mass_kg: Float32,
    pan: Float32,
) abi("C") -> Int32:
    """Triggers a freestanding modal foley impact scaled by material, impulse, and mass."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    var imp = _w_clamp(impulse, 0.0, 200.0, 0.0)
    if imp <= Float32(0.01):
        return Int32(-2)
    var mass = _w_clamp(mass_kg, 0.05, 500.0, 1.0)
    var m_id = Int(material_id)
    # Material-specific fundamental frequency (Hz) and decay duration (s) matching ModalFoleyBank presets
    var base_hz = Float32(280.0)
    var dur_s = Float32(0.24)
    if m_id == 0:  # wood
        base_hz = Float32(220.0); dur_s = Float32(0.18)
    elif m_id == 1:  # steel
        base_hz = Float32(620.0); dur_s = Float32(0.65)
    elif m_id == 2:  # stone
        base_hz = Float32(190.0); dur_s = Float32(0.14)
    elif m_id == 3:  # glass
        base_hz = Float32(980.0); dur_s = Float32(0.55)
    elif m_id == 4:  # ceramic
        base_hz = Float32(740.0); dur_s = Float32(0.32)
    elif m_id == 5:  # foliage
        base_hz = Float32(140.0); dur_s = Float32(0.11)
    elif m_id == 6:  # water
        base_hz = Float32(420.0); dur_s = Float32(0.35)
    elif m_id == 7:  # cloth
        base_hz = Float32(115.0); dur_s = Float32(0.09)
    elif m_id >= 8 and m_id < 8 + WASM_MAX_CUSTOM_FOLEY:
        var cidx = m_id - 8
        if eng.custom_foley[cidx].active:
            var pitch_scale_c = exp(-Float32(0.28) * log_approx_f32(mass))
            var vel_c = _w_clamp(imp / (imp + Float32(3.5)), 0.05, 1.5, 0.5)
            return Int32(eng.note_on_foley_recipe(cidx, pitch_scale_c, vel_c, _w_clamp(pan, -1.0, 1.0, 0.0)))
    # Mass pitch scaling: f ~ m^(-0.28)
    var pitch_scale = exp(-Float32(0.28) * log_approx_f32(mass))
    var hz = _w_clamp(base_hz * pitch_scale, 45.0, 4800.0, base_hz)
    var vel = _w_clamp(imp / (imp + Float32(3.5)), 0.05, 1.5, 0.5)
    return Int32(eng.note_on(WASM_VOICE_MODAL, hz, vel, _w_clamp(pan, -1.0, 1.0, 0.0), dur_s))


@export("flint_audio_load_foley_params")
def flint_audio_load_foley_params(
    engine_ptr: Int,
    slot: Int32,
    base_freq_hz: Float32,
    base_decay_sec: Float32,
    hardness: Float32,
    ddsp_gain: Float32,
    ddsp_centroid_hz: Float32,
) abi("C") -> Int32:
    """Loads compact custom `.flfoley` / DDSP modal foley parameters into `WasmAudioEngine` slot `0..15`.
    Returns the runtime `material_id` (`8 + slot`) usable in `flint_audio_foley_hit` / `flint_audio_foley_3d`."""
    if engine_ptr == 0:
        return Int32(-1)
    var s = Int(slot)
    if s < 0 or s >= WASM_MAX_CUSTOM_FOLEY:
        return Int32(-2)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.custom_foley[s] = WasmFoleyParams.from_simple(
        base_freq_hz,
        base_decay_sec,
        hardness,
        ddsp_gain,
        ddsp_centroid_hz,
    )
    return Int32(8 + s)


@export("flint_audio_load_foley_recipe_40f")
def flint_audio_load_foley_recipe_40f(
    engine_ptr: Int,
    slot: Int32,
    params_ptr: Int,
) abi("C") -> Int32:
    """Loads a full 40-float `ModalMaterialRecipe.to_wasm_worklet_params_full()` buffer (8 modal
    ratios/decays/gains + scrape Q/roughness + 8-band CytomicSVF DDSP noise) into `WasmAudioEngine`
    slot `0..15`. Returns the runtime `material_id` (`8 + slot`)."""
    if engine_ptr == 0 or params_ptr == 0:
        return Int32(-1)
    var s = Int(slot)
    if s < 0 or s >= WASM_MAX_CUSTOM_FOLEY:
        return Int32(-2)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.custom_foley[s] = WasmFoleyParams.from_ptr_40f(params_ptr)
    return Int32(8 + s)


@always_inline
def log_approx_f32(x: Float32) -> Float32:
    """Zero-libm deterministic natural log approximation for freestanding WASM (`x > 0`)."""
    var v = max(Float32(1e-5), x)
    var k = Float32(0.0)
    while v > Float32(2.0):
        v *= Float32(0.5)
        k += Float32(0.69314718)
    while v < Float32(0.5):
        v *= Float32(2.0)
        k -= Float32(0.69314718)
    var y = (v - Float32(1.0)) / (v + Float32(1.0))
    var y2 = y * y
    return k + Float32(2.0) * y * (Float32(1.0) + y2 * (Float32(0.33333334) + y2 * Float32(0.2)))


# ==============================================================================
# Spatial AudioWorklet v2 C-ABI Exports (FOA, Biome, Vehicle, 3D Foley, RT60)
# ==============================================================================

@export("flint_audio_set_listener_quat")
def flint_audio_set_listener_quat(
    engine_ptr: Int, qx: Float32, qy: Float32, qz: Float32, qw: Float32
) abi("C") -> Int32:
    """Sets listener orientation quaternion for 4-channel ACN/SN3D FOA soundfield rotation."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.foa.set_listener_quat(qx, qy, qz, qw)
    return Int32(0)


@export("flint_audio_set_biome")
def flint_audio_set_biome(
    engine_ptr: Int,
    wind_speed: Float32,
    rain_intensity: Float32,
    foliage_density: Float32,
    wind_dir_x: Float32,
    wind_dir_z: Float32,
) abi("C") -> Int32:
    """Updates zero-WAV procedural wind, rain, and foliage rustle FOA soundscape inputs."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.biome.wind_speed = _w_clamp(wind_speed, 0.0, 40.0, 0.0)
    eng.biome.rain_intensity = _w_clamp(rain_intensity, 0.0, 1.0, 0.0)
    eng.biome.foliage_density = _w_clamp(foliage_density, 0.0, 1.0, 0.5)
    eng.biome.wind_dir_x = _w_clamp(wind_dir_x, -10.0, 10.0, 1.0)
    eng.biome.wind_dir_z = _w_clamp(wind_dir_z, -10.0, 10.0, 0.0)
    return Int32(0)


@export("flint_audio_set_vehicle")
def flint_audio_set_vehicle(
    engine_ptr: Int,
    rpm: Float32,
    throttle: Float32,
    tire_slip: Float32,
    speed_mps: Float32,
) abi("C") -> Int32:
    """Updates zero-WAV procedural harmonic vehicle engine & tire-slip FOA channel."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    eng.vehicle.rpm = _w_clamp(rpm, 0.0, 12000.0, 0.0)
    eng.vehicle.throttle = _w_clamp(throttle, 0.0, 1.0, 0.0)
    eng.vehicle.tire_slip = _w_clamp(tire_slip, 0.0, 2.0, 0.0)
    eng.vehicle.speed_mps = _w_clamp(speed_mps, 0.0, 120.0, 0.0)
    return Int32(0)


@export("flint_audio_foley_3d")
def flint_audio_foley_3d(
    engine_ptr: Int,
    material_id: Int32,
    impulse: Float32,
    mass_kg: Float32,
    dir_x: Float32,
    dir_y: Float32,
    dir_z: Float32,
) abi("C") -> Int32:
    """Triggers a 3D FOA-spatialized modal foley impact encoded along `(dir_x, dir_y, dir_z)`."""
    var slot = flint_audio_foley_hit(engine_ptr, material_id, impulse, mass_kg, Float32(0.0))
    if slot < Int32(0):
        return slot
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    var g = _w_foa_dir_gains(dir_x, dir_y, dir_z)
    var sidx = Int(slot)
    eng.voices[sidx].is_spatial = True
    eng.voices[sidx].foa_w = g[0]
    eng.voices[sidx].foa_y = g[1]
    eng.voices[sidx].foa_z = g[2]
    eng.voices[sidx].foa_x = g[3]
    return slot


@export("flint_audio_set_room_rt60")
def flint_audio_set_room_rt60(
    engine_ptr: Int, rt60_sec: Float32, wet: Float32
) abi("C") -> Int32:
    """Maps a Sabine `RT60` estimate (seconds) smoothly onto the inline 4x4 FDN reverb."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    var rt = _w_clamp(rt60_sec, 0.12, 6.0, 1.0)
    var fb = _w_clamp(Float32(0.28) + Float32(0.64) * (rt / (rt + Float32(0.85))), 0.15, 0.93, 0.74)
    var damp = _w_clamp(Float32(0.62) - rt * Float32(0.11), 0.12, 0.85, 0.34)
    eng.reverb.target_feedback = fb
    eng.reverb.target_damp = damp
    eng.reverb.target_wet = _w_clamp(wet, 0.0, 1.5, 0.24)
    eng.active_rt60_sec = rt
    return Int32(0)


@export("flint_audio_set_bus")
def flint_audio_set_bus(
    engine_ptr: Int, bus_id: Int32, gain: Float32, muted: Int32
) abi("C") -> Int32:
    """Configures one of the 6 mixer buses (MASTER/SFX/MUSIC/VOICE/AMBIENT/UI) in `WasmAudioEngine`."""
    if engine_ptr == 0:
        return Int32(-1)
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=engine_ptr)[unsafe_offset=0]
    return Int32(0) if eng.set_bus(Int(bus_id), gain, muted != 0) else Int32(-2)

@export("flint_audio_schedule_pattern")
def flint_audio_schedule_pattern(
    ptr: Int, data: Int, count: Int, period: Float32, delay_frames: Float64
) abi("C") -> Int32:
    """Replace one pending revision. A negative delay quantizes to the next cycle."""
    if ptr == 0 or data == 0 or count < 0 or count > WASM_MAX_PATTERN_STEPS or not isfinite(period) or period < 0.25 or not isfinite(delay_frames):
        return -1
    ref eng = Pointer[WasmAudioEngine, MutAnyOrigin](unsafe_from_address=ptr)[unsafe_offset=0]
    var steps = Pointer[Float32, AnyOrigin[mut=False]](unsafe_from_address=data)
    for i in range(count):
        for field in range(6):
            if not isfinite(steps[unsafe_offset=i * 6 + field]):
                return -1
        if steps[unsafe_offset=i * 6] < 0 or steps[unsafe_offset=i * 6] >= period:
            return -1
    for i in range(count):
        var k = i * 6
        eng.revision_steps[i] = WasmPatternStep(
            True, steps[unsafe_offset=k], Int(steps[unsafe_offset=k + 1]),
            steps[unsafe_offset=k + 2], steps[unsafe_offset=k + 3],
            steps[unsafe_offset=k + 4], steps[unsafe_offset=k + 5],
        )
    eng.revision_count = count
    eng.revision_period = period
    if delay_frames < 0:
        eng.revision_delay = Int64((floor(eng.cycle_pos) + 1 - eng.cycle_pos) * Float64(eng.sample_rate) / Float64(eng.cps) + 0.5)
    else:
        eng.revision_delay = Int64(delay_frames)
    return 0
