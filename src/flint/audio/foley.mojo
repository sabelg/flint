"""Zero-WAV SIMD8 Physics-Driven Modal Foley Synthesizer (`flint.audio.foley`).

Converts rigid-body physics contacts, impulses, tangential slides, angular rolls,
and water splashes directly into deterministic, zero-WAV procedural audio frames:
  - `AcousticMaterialId` & `ModalMaterialPreset`: physically-tuned 8-mode frequency
    ratios, modal decay times, hardness, and scrape/roll noise profiles for
    wood, steel, stone, glass, ceramic, foliage, water, and cloth.
  - `ModalVoice8`: zero-allocation SIMD8 2-pole damped harmonic resonator bank
    evaluating all 8 modes per sample in one vectorized FMA.
  - `ContinuousFoleyVoice`: continuous friction scraping/rolling (PinkNoise +
    speed-swept CytomicSVF + Hertzian micro-impact grain train + SIMD8 body modes)
    and 6-bubble Minnaert chirping water splash synthesis (`f = 3.26 / R`).
  - `ModalFoleyBank` & `FoleySynthesizer`: fixed-capacity zero-allocation voice
    pools with energy-conserving voice stealing, per-pair cooldown gating,
    velocity/mass frequency scaling, and direct `CachedContact` / `PhysicsEvent`
    intake.
"""
from std.collections import List
from std.math import abs, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from std.memory import bitcast
from flint.assets.json import parse_json
from flint.core.math import Vec3
from flint.platform.os import read_bytes, write_bytes
from flint.platform.dsp import (
    CytomicSVF,
    DSP_PI,
    DSP_TAU,
    PinkNoise,
    equal_power_gains,
    hash_white_noise,
    soft_clip_tanh,
)
from flint.physics.events import (
    CachedContact,
    EVENT_HIT,
    EVENT_JOINT_BREAK,
    EVENT_WATER_ENTER,
    PhysicsEvent,
)

# Material IDs aligned across procedural physics & acoustics
comptime FOLEY_MAT_WOOD: Int = 0
comptime FOLEY_MAT_STEEL: Int = 1
comptime FOLEY_MAT_STONE: Int = 2
comptime FOLEY_MAT_GLASS: Int = 3
comptime FOLEY_MAT_CERAMIC: Int = 4
comptime FOLEY_MAT_FOLIAGE: Int = 5
comptime FOLEY_MAT_WATER: Int = 6
comptime FOLEY_MAT_CLOTH: Int = 7
comptime FOLEY_MAT_COUNT: Int = 8

# Continuous foley voice modes
comptime FOLEY_MODE_SCRAPE: Int = 0
comptime FOLEY_MODE_ROLL: Int = 1
comptime FOLEY_MODE_SPLASH: Int = 2

# Fixed-capacity zero-allocation bank sizes
comptime FOLEY_MAX_IMPACT_VOICES: Int = 16
comptime FOLEY_MAX_CONTINUOUS_VOICES: Int = 8
comptime FOLEY_MAX_COOLDOWNS: Int = 32
comptime FOLEY_MAX_CUSTOM_PRESETS: Int = 32
comptime FOLEY_MAX_BODY_PROFILES: Int = 128

comptime _F32x8 = SIMD[DType.float32, 8]


@always_inline
def _clamp_f32(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _cbrt_pos(x: Float32) -> Float32:
    """Fast positive cube-root via `exp(log(x) / 3)` with finite clamping."""
    var safe = max(Float32(1.0e-4), min(Float32(1.0e6), x)) if isfinite(x) else Float32(1.0)
    return exp(log(safe) * Float32(0.33333334))


@always_inline
def _mix_seed_u64(a: UInt64, b: UInt64) -> UInt64:
    var x = a ^ (b + UInt64(0x9E3779B97F4A7C15) + (a << 6) + (a >> 2))
    x ^= x >> 30
    x *= UInt64(0xBF58476D1CE4E5B9)
    x ^= x >> 27
    x *= UInt64(0x94D049BB133111EB)
    return x ^ (x >> 31)


@fieldwise_init
struct AcousticMaterialId(Copyable, ImplicitlyCopyable, Movable):
    """Typed identifier for physical foley acoustic material presets."""
    var id: Int

    comptime WOOD: Int = FOLEY_MAT_WOOD
    comptime STEEL: Int = FOLEY_MAT_STEEL
    comptime STONE: Int = FOLEY_MAT_STONE
    comptime GLASS: Int = FOLEY_MAT_GLASS
    comptime CERAMIC: Int = FOLEY_MAT_CERAMIC
    comptime FOLIAGE: Int = FOLEY_MAT_FOLIAGE
    comptime WATER: Int = FOLEY_MAT_WATER
    comptime CLOTH: Int = FOLEY_MAT_CLOTH

    def __init__(out self):
        self.id = FOLEY_MAT_WOOD

    @staticmethod
    def from_name(name: String) -> AcousticMaterialId:
        if name == "steel" or name == "metal" or name == "iron":
            return AcousticMaterialId(FOLEY_MAT_STEEL)
        if name == "stone" or name == "concrete" or name == "rock":
            return AcousticMaterialId(FOLEY_MAT_STONE)
        if name == "glass" or name == "crystal":
            return AcousticMaterialId(FOLEY_MAT_GLASS)
        if name == "ceramic" or name == "porcelain" or name == "clay":
            return AcousticMaterialId(FOLEY_MAT_CERAMIC)
        if name == "foliage" or name == "leaves" or name == "bush" or name == "grass":
            return AcousticMaterialId(FOLEY_MAT_FOLIAGE)
        if name == "water" or name == "liquid" or name == "splash":
            return AcousticMaterialId(FOLEY_MAT_WATER)
        if name == "cloth" or name == "fabric" or name == "carpet":
            return AcousticMaterialId(FOLEY_MAT_CLOTH)
        return AcousticMaterialId(FOLEY_MAT_WOOD)

    def name(self) -> String:
        if self.id == FOLEY_MAT_STEEL:
            return "steel"
        if self.id == FOLEY_MAT_STONE:
            return "stone"
        if self.id == FOLEY_MAT_GLASS:
            return "glass"
        if self.id == FOLEY_MAT_CERAMIC:
            return "ceramic"
        if self.id == FOLEY_MAT_FOLIAGE:
            return "foliage"
        if self.id == FOLEY_MAT_WATER:
            return "water"
        if self.id == FOLEY_MAT_CLOTH:
            return "cloth"
        return "wood"


@fieldwise_init
struct ModalMaterialPreset(Copyable, ImplicitlyCopyable, Movable):
    """Physically-tuned 8-mode modal + scrape/roll profile for one material."""
    var material_id: Int
    var base_freq_hz: Float32
    var mode_ratios: _F32x8
    var mode_gains: _F32x8
    var mode_decays: _F32x8
    var base_decay_sec: Float32
    var hardness: Float32
    var scrape_center_hz: Float32
    var scrape_q: Float32
    var scrape_roughness: Float32
    var scrape_gain: Float32
    var roll_rumble_hz: Float32
    var roll_grain_rate: Float32
    var roll_gain: Float32
    var ref_mass_kg: Float32


def modal_material_preset(material_id: Int) -> ModalMaterialPreset:
    """Returns the physically-tuned SIMD8 modal & friction preset for `material_id`."""
    var mid = material_id
    if mid < 0 or mid >= FOLEY_MAT_COUNT:
        mid = FOLEY_MAT_WOOD

    if mid == FOLEY_MAT_STEEL:
        # Bright inharmonic plate/bar modes with long metallic ring
        return ModalMaterialPreset(
            FOLEY_MAT_STEEL,
            420.0,
            _F32x8(1.000, 1.583, 2.241, 2.917, 3.762, 4.614, 5.830, 7.190),
            _F32x8(1.00, 0.84, 0.72, 0.62, 0.50, 0.40, 0.30, 0.22),
            _F32x8(1.00, 0.90, 0.80, 0.72, 0.62, 0.52, 0.44, 0.36),
            0.85,
            0.94,
            2600.0,
            3.2,
            0.45,
            0.85,
            155.0,
            24.0,
            0.62,
            2.0,
        )
    if mid == FOLEY_MAT_STONE:
        # Dense high-stiffness mineral modes, crisp transient, quick decay
        return ModalMaterialPreset(
            FOLEY_MAT_STONE,
            310.0,
            _F32x8(1.000, 1.430, 2.110, 2.860, 3.620, 4.490, 5.510, 6.720),
            _F32x8(1.00, 0.78, 0.60, 0.46, 0.34, 0.25, 0.18, 0.12),
            _F32x8(1.00, 0.74, 0.56, 0.42, 0.32, 0.24, 0.18, 0.14),
            0.14,
            0.88,
            1350.0,
            1.4,
            0.82,
            0.92,
            110.0,
            32.0,
            0.88,
            4.0,
        )
    if mid == FOLEY_MAT_GLASS:
        # High crystalline shimmer, narrow pure resonances, long sparkling tail
        return ModalMaterialPreset(
            FOLEY_MAT_GLASS,
            980.0,
            _F32x8(1.000, 1.498, 2.194, 2.931, 3.845, 4.820, 5.910, 7.040),
            _F32x8(1.00, 0.88, 0.76, 0.64, 0.54, 0.42, 0.32, 0.24),
            _F32x8(1.00, 0.92, 0.84, 0.76, 0.68, 0.58, 0.48, 0.40),
            0.72,
            0.97,
            4200.0,
            4.5,
            0.25,
            0.70,
            240.0,
            18.0,
            0.45,
            0.6,
        )
    if mid == FOLEY_MAT_CERAMIC:
        # Hollow brittle porcelain ping with tight bright upper partials
        return ModalMaterialPreset(
            FOLEY_MAT_CERAMIC,
            720.0,
            _F32x8(1.000, 1.620, 2.380, 3.190, 4.050, 5.120, 6.240, 7.480),
            _F32x8(1.00, 0.82, 0.68, 0.52, 0.40, 0.30, 0.22, 0.16),
            _F32x8(1.00, 0.82, 0.66, 0.54, 0.42, 0.34, 0.26, 0.20),
            0.34,
            0.91,
            3100.0,
            3.0,
            0.50,
            0.78,
            190.0,
            22.0,
            0.58,
            0.9,
        )
    if mid == FOLEY_MAT_FOLIAGE:
        # Soft organic rustle: heavily damped low modes + crisp high brush noise
        return ModalMaterialPreset(
            FOLEY_MAT_FOLIAGE,
            195.0,
            _F32x8(1.000, 1.370, 1.890, 2.540, 3.410, 4.320, 5.650, 7.120),
            _F32x8(0.45, 0.40, 0.52, 0.60, 0.58, 0.48, 0.38, 0.30),
            _F32x8(1.00, 0.75, 0.60, 0.50, 0.42, 0.34, 0.26, 0.20),
            0.06,
            0.24,
            3400.0,
            0.95,
            0.92,
            1.05,
            280.0,
            40.0,
            0.50,
            0.4,
        )
    if mid == FOLEY_MAT_WATER:
        # Resonant cavity + splash bubble carrier profile
        return ModalMaterialPreset(
            FOLEY_MAT_WATER,
            340.0,
            _F32x8(1.000, 1.320, 1.780, 2.310, 2.950, 3.740, 4.680, 5.820),
            _F32x8(0.95, 0.80, 0.68, 0.54, 0.42, 0.32, 0.22, 0.15),
            _F32x8(1.00, 0.85, 0.72, 0.60, 0.48, 0.38, 0.30, 0.22),
            0.22,
            0.35,
            1750.0,
            1.6,
            0.75,
            0.95,
            180.0,
            28.0,
            0.65,
            1.0,
        )
    if mid == FOLEY_MAT_CLOTH:
        # Soft broadband muffled thump & fabric swish
        return ModalMaterialPreset(
            FOLEY_MAT_CLOTH,
            125.0,
            _F32x8(1.000, 1.290, 1.740, 2.280, 2.910, 3.650, 4.440, 5.310),
            _F32x8(0.85, 0.52, 0.36, 0.24, 0.18, 0.14, 0.10, 0.08),
            _F32x8(1.00, 0.70, 0.50, 0.38, 0.28, 0.22, 0.16, 0.12),
            0.055,
            0.16,
            1600.0,
            0.75,
            0.65,
            0.72,
            90.0,
            14.0,
            0.35,
            0.5,
        )
    # Default: FOLEY_MAT_WOOD (warm resonant timber bar / hollow crate)
    return ModalMaterialPreset(
        FOLEY_MAT_WOOD,
        215.0,
        _F32x8(1.000, 1.470, 2.090, 2.760, 3.520, 4.380, 5.420, 6.610),
        _F32x8(1.00, 0.82, 0.64, 0.48, 0.35, 0.24, 0.16, 0.10),
        _F32x8(1.00, 0.78, 0.60, 0.46, 0.36, 0.28, 0.21, 0.15),
        0.19,
        0.58,
        920.0,
        1.7,
        0.68,
        0.82,
        95.0,
        20.0,
        0.74,
        1.5,
    )


struct ModalVoice8(Copyable, ImplicitlyCopyable, Movable):
    """SIMD8 8-mode damped harmonic resonator voice (zero heap allocation).

    Evaluates all 8 physical resonance modes per sample in a single SIMD8 FMA:
    `y0 = c1 * y1 - c2 * y2 + gain * excitation`.
    """
    var active: Bool
    var material_id: Int
    var c1: _F32x8
    var c2: _F32x8
    var gain: _F32x8
    var y1: _F32x8
    var y2: _F32x8
    var pan_l: Float32
    var pan_r: Float32
    var volume: Float32
    var energy: Float32
    var age_samples: Int
    var max_samples: Int
    var exc_len: Int
    var exc_pos: Int
    var exc_lp: Float32
    var hardness: Float32
    var seed: Int
    var pair_key: UInt64
    # Inline 8-band SIMD8 Cytomic SVF DDSP filtered-noise transient texture (zero heap alloc)
    var ddsp_gains: _F32x8
    var ddsp_a1: _F32x8
    var ddsp_a2: _F32x8
    var ddsp_a3: _F32x8
    var ddsp_ic1: _F32x8
    var ddsp_ic2: _F32x8
    var ddsp_env: Float32
    var ddsp_decay_mul: Float32
    var ddsp_active: Bool
    # Per-voice 3D spatialization & BVH8 occlusion metadata (for Woodworth ITD + LPF + FOA routing)
    var has_world_pos: Bool
    var world_pos: Vec3
    var occlusion_gain: Float32
    var occlusion_cutoff_hz: Float32

    def __init__(out self):
        self.active = False
        self.material_id = FOLEY_MAT_WOOD
        self.c1 = _F32x8(0.0)
        self.c2 = _F32x8(0.0)
        self.gain = _F32x8(0.0)
        self.y1 = _F32x8(0.0)
        self.y2 = _F32x8(0.0)
        self.pan_l = 0.7071
        self.pan_r = 0.7071
        self.volume = 0.0
        self.energy = 0.0
        self.age_samples = 0
        self.max_samples = 0
        self.exc_len = 0
        self.exc_pos = 0
        self.exc_lp = 0.0
        self.hardness = 0.5
        self.seed = 0
        self.pair_key = 0
        self.ddsp_gains = _F32x8(0.0)
        self.ddsp_a1 = _F32x8(0.0)
        self.ddsp_a2 = _F32x8(0.0)
        self.ddsp_a3 = _F32x8(0.0)
        self.ddsp_ic1 = _F32x8(0.0)
        self.ddsp_ic2 = _F32x8(0.0)
        self.ddsp_env = 0.0
        self.ddsp_decay_mul = 0.999
        self.ddsp_active = False
        self.has_world_pos = False
        self.world_pos = Vec3()
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0

    def configure_ddsp_noise(
        mut self,
        band_gains: _F32x8,
        decay_sec: Float32,
        sample_rate: Float32,
    ):
        """Configures the 8-band SIMD8 Cytomic bandpass SVF filterbank for runtime `.flfoley`/DDSP noise."""
        var sr = _clamp_f32(sample_rate, 8000.0, 192000.0, 48000.0)
        var centers = _F32x8(140.0, 280.0, 560.0, 1120.0, 2240.0, 4480.0, 8000.0, 11520.0)
        var k_damp = Float32(0.75)  # Q ≈ 1.33 musical bandpass per octave band
        var a1 = _F32x8(0.0)
        var a2 = _F32x8(0.0)
        var a3 = _F32x8(0.0)
        var any_gain = False
        for b in range(8):
            var g_band = max(Float32(0.0), min(Float32(2.0), band_gains[b]))
            if g_band > Float32(1.0e-4):
                any_gain = True
            var fc = min(sr * Float32(0.42), centers[b])
            var w = Float32(DSP_PI) * fc / sr
            var g = sin(w) / max(Float32(1.0e-4), cos(w))
            var ca1 = Float32(1.0) / (Float32(1.0) + g * (g + k_damp))
            a1[b] = ca1
            a2[b] = g * ca1
            a3[b] = g * g * ca1
        self.ddsp_gains = band_gains
        self.ddsp_a1 = a1
        self.ddsp_a2 = a2
        self.ddsp_a3 = a3
        self.ddsp_ic1 = _F32x8(0.0)
        self.ddsp_ic2 = _F32x8(0.0)
        self.ddsp_env = Float32(1.0) if any_gain else Float32(0.0)
        var tau = max(Float32(0.008), min(Float32(2.0), decay_sec))
        self.ddsp_decay_mul = exp(-Float32(3.0) / (tau * sr))
        self.ddsp_active = any_gain

    def trigger(
        mut self,
        material_id: Int,
        impulse: Float32,
        speed: Float32,
        mass_kg: Float32,
        pan: Float32,
        sample_rate: Float32,
        seed: Int,
        other_material_id: Int = -1,
        pair_key: UInt64 = 0,
    ):
        var preset = modal_material_preset(material_id)
        self.trigger_preset(preset, impulse, speed, mass_kg, pan, sample_rate, seed, other_material_id, pair_key)

    def trigger_preset(
        mut self,
        preset: ModalMaterialPreset,
        impulse: Float32,
        speed: Float32,
        mass_kg: Float32,
        pan: Float32,
        sample_rate: Float32,
        seed: Int,
        other_material_id: Int = -1,
        pair_key: UInt64 = 0,
    ):
        var sr = _clamp_f32(sample_rate, 8000.0, 192000.0, 48000.0)
        var imp = _clamp_f32(impulse, 0.0, 500.0, 1.0)
        var spd = _clamp_f32(speed, 0.0, 120.0, 1.0)
        var mass = _clamp_f32(mass_kg, 0.05, 500.0, preset.ref_mass_kg)

        # Pair hardness blending when two materials collide
        var hard = preset.hardness
        if other_material_id >= 0 and other_material_id < FOLEY_MAT_COUNT:
            var other = modal_material_preset(other_material_id)
            hard = (preset.hardness + other.hardness) * Float32(0.5)

        # Mass-scaled fundamental frequency: heavier objects pitch down by (ref/mass)^(1/3)
        var mass_scale = _cbrt_pos(preset.ref_mass_kg / mass)
        # Subtle deterministic pitch jitter (+/- 3.5%) so repeated hits sound organic
        var jitter = Float32(1.0) + hash_white_noise(seed * 17 + 3) * Float32(0.035)
        var f0 = _clamp_f32(preset.base_freq_hz * mass_scale * jitter, 32.0, sr * Float32(0.20), 220.0)

        # Velocity/impulse brightness and amplitude scaling
        var vel_norm = _clamp_f32(sqrt(max(Float32(0.0), imp * Float32(0.18) + spd * Float32(0.12))), 0.05, 2.5, 0.5)
        var vol = min(Float32(1.35), vel_norm * Float32(0.62))

        # Decay scales modestly with mass (heavier objects ring slightly longer)
        var decay_scale = _clamp_f32(_cbrt_pos(mass / preset.ref_mass_kg), 0.55, 1.85, 1.0)
        var base_tau = _clamp_f32(preset.base_decay_sec * decay_scale, 0.015, 2.4, 0.18)

        # Hertzian contact pulse length: harder strikes -> shorter, sharper pulse
        var pulse_ms = Float32(0.35) + (Float32(1.0) - hard) * Float32(3.8)
        self.exc_len = max(4, min(320, Int(pulse_ms * Float32(0.001) * sr)))
        self.exc_pos = 0
        self.exc_lp = 0.0

        var c1_vec = _F32x8(0.0)
        var c2_vec = _F32x8(0.0)
        var g_vec = _F32x8(0.0)

        var bright = _clamp_f32(Float32(0.35) + hard * Float32(0.55) + min(Float32(1.0), spd * Float32(0.08)) * Float32(0.25), 0.25, 1.25, 0.7)
        var pulse_norm = Float32(1.0) / max(Float32(2.0), Float32(self.exc_len) * Float32(0.35))

        for i in range(8):
            var ratio = preset.mode_ratios[i]
            var freq = min(sr * Float32(0.45), max(Float32(28.0), f0 * ratio))
            var tau = max(Float32(0.005), base_tau * preset.mode_decays[i])
            var r = exp(Float32(-1.0) / (tau * sr))
            var w = DSP_TAU * freq / sr
            var sin_w = max(Float32(0.012), sin(w))
            c1_vec[i] = Float32(2.0) * r * cos(w)
            c2_vec[i] = r * r
            # Higher modes gain energy on harder/faster strikes; sin(w) normalizes resonator peak across frequency & tau
            var mode_bright = Float32(1.0) if i == 0 else _clamp_f32(
                Float32(1.0) + (bright - Float32(0.75)) * (Float32(i) * Float32(0.14)),
                0.20,
                1.60,
                1.0,
            )
            var det_var = Float32(1.0) + hash_white_noise(seed * 31 + i * 13 + 7) * Float32(0.12)
            g_vec[i] = preset.mode_gains[i] * mode_bright * det_var * sin_w * pulse_norm * Float32(0.42)

        self.c1 = c1_vec
        self.c2 = c2_vec
        self.gain = g_vec
        self.y1 = _F32x8(0.0)
        self.y2 = _F32x8(0.0)

        var pg = equal_power_gains(_clamp_f32(pan, -1.0, 1.0, 0.0))
        self.pan_l = pg[0]
        self.has_world_pos = False
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0
        self.pan_r = pg[1]
        self.volume = vol
        self.energy = vol
        self.material_id = preset.material_id
        self.hardness = hard
        self.seed = seed
        self.pair_key = pair_key
        self.age_samples = 0
        # 5*tau ring duration capped at 2.5 seconds
        self.max_samples = max(256, min(Int(sr * Float32(2.5)), Int(base_tau * Float32(5.2) * sr)))
        self.active = True

    @always_inline
    def step(mut self) -> Float32:
        if not self.active:
            return Float32(0.0)
        var ex = Float32(0.0)
        if self.exc_pos < self.exc_len:
            var u = (Float32(self.exc_pos) + Float32(0.5)) / Float32(self.exc_len)
            var hertz = sin(DSP_PI * u)
            var grit = hash_white_noise(self.seed + self.exc_pos * 19 + 5)
            # Soft materials (foliage/cloth) get more broadband rustle noise
            var noise_mix = Float32(0.22) + (Float32(1.0) - self.hardness) * Float32(0.55)
            var raw_ex = hertz * (Float32(1.0) - noise_mix * Float32(0.45)) + grit * hertz * noise_mix
            var lp_alpha = Float32(0.18) + self.hardness * Float32(0.75)
            self.exc_lp += (raw_ex - self.exc_lp) * lp_alpha
            ex = self.exc_lp
            self.exc_pos += 1

        # Vectorized 8-mode resonator step
        var y0 = self.c1 * self.y1 - self.c2 * self.y2 + self.gain * _F32x8(ex)
        self.y2 = self.y1
        self.y1 = y0

        var sum_out = y0.reduce_add()
        # Inline vectorized 8-band Cytomic SVF DDSP filtered-noise transient texture
        if self.ddsp_active and self.ddsp_env > Float32(1.0e-4):
            var w0 = hash_white_noise(self.seed + self.age_samples * 31 + 11)
            var v0 = _F32x8(w0)
            var v3 = v0 - self.ddsp_ic2
            var v1 = self.ddsp_a1 * self.ddsp_ic1 + self.ddsp_a2 * v3
            var v2 = self.ddsp_ic2 + self.ddsp_a2 * self.ddsp_ic1 + self.ddsp_a3 * v3
            self.ddsp_ic1 = v1 * _F32x8(2.0) - self.ddsp_ic1
            self.ddsp_ic2 = v2 * _F32x8(2.0) - self.ddsp_ic2
            # Bandpass output per Cytomic SVF = v1
            var ddsp_sample = (v1 * self.ddsp_gains).reduce_add() * self.ddsp_env * Float32(0.35)
            sum_out += ddsp_sample
            self.ddsp_env *= self.ddsp_decay_mul
        if not isfinite(sum_out):
            self.active = False
            self.y1 = _F32x8(0.0)
            self.y2 = _F32x8(0.0)
            return Float32(0.0)

        var out = sum_out * self.volume * Float32(0.42)
        var a_out = abs(out)
        self.energy = self.energy * Float32(0.996) + a_out * Float32(0.004)
        self.age_samples += 1

        if self.age_samples >= self.max_samples or (
            self.exc_pos >= self.exc_len and self.age_samples > 256 and self.energy < Float32(1.0e-5)
        ):
            self.active = False
        return out


struct ContinuousFoleyVoice(Copyable, Movable):
    """Zero-allocation continuous scrape, roll, and Minnaert-bubble water splash voice."""
    var active: Bool
    var mode: Int
    var material_id: Int
    var contact_key: UInt64
    var target_gain: Float32
    var cur_gain: Float32
    var slide_speed: Float32
    var roll_omega: Float32
    var pan_l: Float32
    var pan_r: Float32
    var pink: PinkNoise
    var filter_bp: CytomicSVF
    var filter_body: CytomicSVF
    var grain_phase: Float32
    var grain_rate: Float32
    var sample_rate: Float32
    var hold_samples: Int
    var age_samples: Int
    var seed: Int
    # 4-mode compact body coloration (packed into SIMD4)
    var body_c1: SIMD[DType.float32, 4]
    var body_c2: SIMD[DType.float32, 4]
    var body_g: SIMD[DType.float32, 4]
    var body_y1: SIMD[DType.float32, 4]
    var body_y2: SIMD[DType.float32, 4]
    # 6-bubble Minnaert chirping water splash state
    var bub_phase: Array[Float32, 6]
    var bub_freq: Array[Float32, 6]
    var bub_chirp: Array[Float32, 6]
    var bub_env: Array[Float32, 6]
    var bub_decay: Array[Float32, 6]
    var bub_delay: Array[Int, 6]
    # Inline 8-band SIMD8 Cytomic SVF DDSP filtered-noise coloration for `.flfoley` scrape/roll
    var ddsp_gains: _F32x8
    var ddsp_a1: _F32x8
    var ddsp_a2: _F32x8
    var ddsp_a3: _F32x8
    var ddsp_ic1: _F32x8
    var ddsp_ic2: _F32x8
    var ddsp_active: Bool
    # Per-voice 3D spatialization & BVH8 occlusion metadata
    var has_world_pos: Bool
    var world_pos: Vec3
    var occlusion_gain: Float32
    var occlusion_cutoff_hz: Float32

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = _clamp_f32(sample_rate, 8000.0, 192000.0, 48000.0)
        self.active = False
        self.mode = FOLEY_MODE_SCRAPE
        self.material_id = FOLEY_MAT_WOOD
        self.contact_key = 0
        self.target_gain = 0.0
        self.cur_gain = 0.0
        self.slide_speed = 0.0
        self.roll_omega = 0.0
        self.pan_l = 0.7071
        self.pan_r = 0.7071
        self.pink = PinkNoise(1337)
        self.filter_bp = CytomicSVF(1200.0, 1.5, sr)
        self.filter_body = CytomicSVF(220.0, 1.2, sr)
        self.grain_phase = 0.0
        self.grain_rate = 18.0
        self.sample_rate = sr
        self.hold_samples = 0
        self.age_samples = 0
        self.seed = 1337
        self.body_c1 = SIMD[DType.float32, 4](0.0)
        self.body_c2 = SIMD[DType.float32, 4](0.0)
        self.body_g = SIMD[DType.float32, 4](0.0)
        self.body_y1 = SIMD[DType.float32, 4](0.0)
        self.body_y2 = SIMD[DType.float32, 4](0.0)
        self.bub_phase = Array[Float32, 6](fill=0.0)
        self.bub_freq = Array[Float32, 6](fill=400.0)
        self.bub_chirp = Array[Float32, 6](fill=0.0)
        self.bub_env = Array[Float32, 6](fill=0.0)
        self.bub_decay = Array[Float32, 6](fill=0.999)
        self.bub_delay = Array[Int, 6](fill=0)
        self.ddsp_gains = _F32x8(0.0)
        self.ddsp_a1 = _F32x8(0.0)
        self.ddsp_a2 = _F32x8(0.0)
        self.ddsp_a3 = _F32x8(0.0)
        self.ddsp_ic1 = _F32x8(0.0)
        self.ddsp_ic2 = _F32x8(0.0)
        self.ddsp_active = False
        self.has_world_pos = False
        self.world_pos = Vec3()
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0

    def configure_ddsp_noise(mut self, band_gains: _F32x8):
        """Configures 8-band SIMD8 Cytomic bandpass SVF noise shaping for continuous `.flfoley`."""
        var sr = self.sample_rate
        var centers = _F32x8(140.0, 280.0, 560.0, 1120.0, 2240.0, 4480.0, 8000.0, 11520.0)
        var k_damp = Float32(0.75)
        var a1 = _F32x8(0.0)
        var a2 = _F32x8(0.0)
        var a3 = _F32x8(0.0)
        var any_gain = False
        for b in range(8):
            var g_band = max(Float32(0.0), min(Float32(2.0), band_gains[b]))
            if g_band > Float32(1.0e-4):
                any_gain = True
            var fc = min(sr * Float32(0.42), centers[b])
            var w = Float32(DSP_PI) * fc / sr
            var g = sin(w) / max(Float32(1.0e-4), cos(w))
            var ca1 = Float32(1.0) / (Float32(1.0) + g * (g + k_damp))
            a1[b] = ca1
            a2[b] = g * ca1
            a3[b] = g * g * ca1
        self.ddsp_gains = band_gains
        self.ddsp_a1 = a1
        self.ddsp_a2 = a2
        self.ddsp_a3 = a3
        self.ddsp_ic1 = _F32x8(0.0)
        self.ddsp_ic2 = _F32x8(0.0)
        self.ddsp_active = any_gain

    def _configure_body_modes(mut self, preset: ModalMaterialPreset, mass_kg: Float32):
        var mass_scale = _cbrt_pos(preset.ref_mass_kg / max(Float32(0.05), mass_kg))
        var f0 = _clamp_f32(preset.base_freq_hz * mass_scale, 40.0, self.sample_rate * Float32(0.18), 220.0)
        var base_tau = max(Float32(0.015), preset.base_decay_sec * Float32(0.35))
        for i in range(4):
            var freq = min(self.sample_rate * Float32(0.42), max(Float32(36.0), f0 * preset.mode_ratios[i]))
            var tau = max(Float32(0.008), base_tau * preset.mode_decays[i])
            var r = exp(Float32(-1.0) / (tau * self.sample_rate))
            self.body_c1[i] = Float32(2.0) * r * cos(DSP_TAU * freq / self.sample_rate)
            self.body_c2[i] = r * r
            self.body_g[i] = preset.mode_gains[i] * (Float32(1.0) - r) * Float32(4.0)

    def update_scrape_preset(
        mut self,
        contact_key: UInt64,
        preset: ModalMaterialPreset,
        normal_impulse: Float32,
        slide_speed: Float32,
        mass_kg: Float32,
        pan: Float32,
        seed: Int,
        ddsp_bands: _F32x8 = _F32x8(0.0),
        has_ddsp: Bool = False,
    ):
        var spd = _clamp_f32(slide_speed, 0.0, 40.0, 0.0)
        var n_imp = _clamp_f32(normal_impulse, 0.0, 200.0, 1.0)
        var need_init = (not self.active) or self.mode != FOLEY_MODE_SCRAPE or self.contact_key != contact_key or self.material_id != preset.material_id
        if need_init:
            self.active = True
            self.mode = FOLEY_MODE_SCRAPE
            self.material_id = preset.material_id
            self.contact_key = contact_key
            self.seed = seed
            self.pink = PinkNoise(seed + 19)
            self.age_samples = 0
            self.body_y1 = SIMD[DType.float32, 4](0.0)
            self.body_y2 = SIMD[DType.float32, 4](0.0)
            self._configure_body_modes(preset, mass_kg)
            if has_ddsp:
                self.configure_ddsp_noise(ddsp_bands)
            else:
                self.ddsp_active = False

        self.slide_speed = spd
        var speed_norm = min(Float32(1.0), spd / Float32(6.0))
        var load_norm = min(Float32(1.2), sqrt(max(Float32(0.05), n_imp * Float32(0.25))))
        self.target_gain = speed_norm * load_norm * preset.scrape_gain * Float32(0.55)
        var fc = _clamp_f32(
            preset.scrape_center_hz * (Float32(0.55) + speed_norm * Float32(1.35)),
            120.0,
            self.sample_rate * Float32(0.40),
            1200.0,
        )
        self.filter_bp.set_params(fc, preset.scrape_q, self.sample_rate)
        self.grain_rate = Float32(18.0) + spd * Float32(42.0) * (Float32(0.4) + preset.scrape_roughness)
        var pg = equal_power_gains(_clamp_f32(pan, -1.0, 1.0, 0.0))
        self.pan_l = pg[0]
        self.has_world_pos = False
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0
        self.pan_r = pg[1]
        # Keep alive ~80 ms after last physics contact refresh so contacts bridge ticks smoothly
        self.hold_samples = max(256, Int(self.sample_rate * Float32(0.08)))

    def update_scrape(
        mut self,
        contact_key: UInt64,
        material_id: Int,
        normal_impulse: Float32,
        slide_speed: Float32,
        mass_kg: Float32,
        pan: Float32,
        seed: Int,
    ):
        var preset = modal_material_preset(material_id)
        self.update_scrape_preset(contact_key, preset, normal_impulse, slide_speed, mass_kg, pan, seed)

    def update_roll_preset(
        mut self,
        contact_key: UInt64,
        preset: ModalMaterialPreset,
        normal_impulse: Float32,
        angular_vel: Float32,
        mass_kg: Float32,
        pan: Float32,
        seed: Int,
        ddsp_bands: _F32x8 = _F32x8(0.0),
        has_ddsp: Bool = False,
    ):
        var omega = _clamp_f32(abs(angular_vel), 0.0, 80.0, 0.0)
        var n_imp = _clamp_f32(normal_impulse, 0.0, 200.0, 1.0)
        var need_init = (not self.active) or self.mode != FOLEY_MODE_ROLL or self.contact_key != contact_key or self.material_id != preset.material_id
        if need_init:
            self.active = True
            self.mode = FOLEY_MODE_ROLL
            self.material_id = preset.material_id
            self.contact_key = contact_key
            self.seed = seed
            self.pink = PinkNoise(seed + 41)
            self.age_samples = 0
            self.body_y1 = SIMD[DType.float32, 4](0.0)
            self.body_y2 = SIMD[DType.float32, 4](0.0)
            self._configure_body_modes(preset, mass_kg)
            if has_ddsp:
                self.configure_ddsp_noise(ddsp_bands)
            else:
                self.ddsp_active = False

        self.roll_omega = omega
        var omega_norm = min(Float32(1.0), omega / Float32(14.0))
        var load_norm = min(Float32(1.2), sqrt(max(Float32(0.08), n_imp * Float32(0.22))))
        self.target_gain = omega_norm * load_norm * preset.roll_gain * Float32(0.62)
        var rumble_fc = _clamp_f32(
            preset.roll_rumble_hz * (Float32(0.65) + omega_norm * Float32(1.2)),
            45.0,
            1800.0,
            140.0,
        )
        self.filter_body.set_params(rumble_fc, Float32(1.35), self.sample_rate)
        self.filter_bp.set_params(rumble_fc * Float32(3.2), Float32(1.1), self.sample_rate)
        self.grain_rate = max(Float32(6.0), preset.roll_grain_rate * (Float32(0.35) + omega_norm * Float32(1.8)))
        var pg = equal_power_gains(_clamp_f32(pan, -1.0, 1.0, 0.0))
        self.pan_l = pg[0]
        self.has_world_pos = False
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0
        self.pan_r = pg[1]
        self.hold_samples = max(256, Int(self.sample_rate * Float32(0.08)))

    def update_roll(
        mut self,
        contact_key: UInt64,
        material_id: Int,
        normal_impulse: Float32,
        angular_vel: Float32,
        mass_kg: Float32,
        pan: Float32,
        seed: Int,
    ):
        var preset = modal_material_preset(material_id)
        self.update_roll_preset(contact_key, preset, normal_impulse, angular_vel, mass_kg, pan, seed)

    def trigger_splash(
        mut self,
        contact_key: UInt64,
        impulse: Float32,
        entry_speed: Float32,
        mass_kg: Float32,
        pan: Float32,
        seed: Int,
    ):
        var imp = _clamp_f32(impulse, 0.1, 400.0, 2.0)
        var spd = _clamp_f32(entry_speed, 0.1, 60.0, 3.0)
        var mass = _clamp_f32(mass_kg, 0.05, 500.0, 1.0)
        self.active = True
        self.mode = FOLEY_MODE_SPLASH
        self.material_id = FOLEY_MAT_WATER
        self.contact_key = contact_key
        self.seed = seed
        self.pink = PinkNoise(seed + 73)
        self.age_samples = 0
        self.slide_speed = spd

        var amp = min(Float32(1.25), sqrt(imp * Float32(0.15) + spd * Float32(0.18)) * Float32(0.68))
        self.target_gain = amp
        self.cur_gain = amp * Float32(0.35)
        self.hold_samples = max(2048, min(Int(self.sample_rate * Float32(1.1)), Int(self.sample_rate * (Float32(0.28) + min(Float32(0.65), spd * Float32(0.04))))))

        var spray_fc = _clamp_f32(Float32(950.0) + spd * Float32(140.0), 450.0, 5200.0, 1600.0)
        self.filter_bp.set_params(spray_fc, Float32(1.25), self.sample_rate)
        self.filter_body.set_params(Float32(280.0), Float32(0.9), self.sample_rate)

        # Minnaert bubble physics: f = 3.26 / R_meters, rising pitch chirp as bubble ascends
        var mass_scale = _cbrt_pos(mass)
        for i in range(6):
            var u = (hash_white_noise(seed * 29 + i * 11 + 3) + Float32(1.0)) * Float32(0.5)
            # Bubble radius between 1.6 mm and 9.5 mm scaled modestly with body mass
            var radius_m = (Float32(0.0016) + u * Float32(0.0079)) * max(Float32(0.65), min(Float32(2.2), mass_scale))
            var f_minnaert = _clamp_f32(Float32(3.26) / max(Float32(0.0012), radius_m), 260.0, 3200.0, 800.0)
            self.bub_freq[i] = f_minnaert
            self.bub_phase[i] = 0.0
            # Pitch chirp upward (~18-45% over bubble life)
            self.bub_chirp[i] = (Float32(0.18) + u * Float32(0.28)) * f_minnaert / self.sample_rate
            var tau = Float32(0.025) + (Float32(1.0) - u) * Float32(0.075)
            self.bub_decay[i] = exp(Float32(-1.0) / (tau * self.sample_rate))
            self.bub_env[i] = (Float32(0.32) + Float32(0.45) * (Float32(1.0) - Float32(i) * Float32(0.11))) * amp
            # Staggered bubble onset across the splash cavity collapse
            var d_ms = Float32(i) * Float32(14.0) + u * Float32(26.0)
            self.bub_delay[i] = Int(d_ms * Float32(0.001) * self.sample_rate)

        var pg = equal_power_gains(_clamp_f32(pan, -1.0, 1.0, 0.0))
        self.pan_l = pg[0]
        self.has_world_pos = False
        self.occlusion_gain = 1.0
        self.occlusion_cutoff_hz = 20000.0
        self.pan_r = pg[1]

    @always_inline
    def step(mut self) -> Float32:
        if not self.active:
            return Float32(0.0)

        # Hold countdown -> smooth release once contact stops refreshing
        if self.hold_samples > 0:
            self.hold_samples -= 1
        else:
            self.target_gain = 0.0

        var slew = Float32(0.0035) if self.target_gain > self.cur_gain else Float32(0.0018)
        self.cur_gain += (self.target_gain - self.cur_gain) * slew

        var out: Float32
        if self.mode == FOLEY_MODE_SPLASH:
            var t_sec = Float32(self.age_samples) / self.sample_rate
            var spray_env = exp(-t_sec * Float32(6.5)) * min(Float32(1.0), t_sec * Float32(140.0))
            var p = self.pink.next()
            _ = self.filter_bp.process(p)
            var spray = self.filter_bp.bp * spray_env * Float32(0.75)

            var bubbles = Float32(0.0)
            for i in range(6):
                if self.bub_delay[i] > 0:
                    self.bub_delay[i] -= 1
                    continue
                if self.bub_env[i] > Float32(1.0e-4):
                    var f_cur = min(self.sample_rate * Float32(0.42), self.bub_freq[i])
                    self.bub_phase[i] += f_cur / self.sample_rate
                    if self.bub_phase[i] >= Float32(1.0):
                        self.bub_phase[i] -= floor(self.bub_phase[i])
                    bubbles += sin(self.bub_phase[i] * DSP_TAU) * self.bub_env[i]
                    self.bub_freq[i] += self.bub_chirp[i]
                    self.bub_env[i] *= self.bub_decay[i]

            out = (spray + bubbles * Float32(0.48)) * self.cur_gain
        elif self.mode == FOLEY_MODE_ROLL:
            var p = self.pink.next()
            self.grain_phase += self.grain_rate / self.sample_rate
            var grain = Float32(0.0)
            if self.grain_phase >= Float32(1.0):
                self.grain_phase -= floor(self.grain_phase)
                var rnd = (hash_white_noise(self.seed + self.age_samples * 7) + Float32(1.0)) * Float32(0.5)
                grain = Float32(0.45) + rnd * Float32(0.55)
            # Low rumble modulation + contact surface bumps
            var rumble = self.filter_body.process(p * Float32(0.85) + grain * Float32(0.65))
            _ = self.filter_bp.process(p * Float32(0.45) + grain * Float32(0.35))
            var exc = rumble * Float32(0.65) + self.filter_bp.bp * Float32(0.35)
            var y0 = self.body_c1 * self.body_y1 - self.body_c2 * self.body_y2 + self.body_g * SIMD[DType.float32, 4](exc)
            self.body_y2 = self.body_y1
            self.body_y1 = y0
            var ddsp_out = Float32(0.0)
            if self.ddsp_active:
                var v0 = _F32x8(p * Float32(0.75) + grain * Float32(0.45))
                var v3 = v0 - self.ddsp_ic2
                var v1 = self.ddsp_a1 * self.ddsp_ic1 + self.ddsp_a2 * v3
                var v2 = self.ddsp_ic2 + self.ddsp_a2 * self.ddsp_ic1 + self.ddsp_a3 * v3
                self.ddsp_ic1 = _F32x8(2.0) * v1 - self.ddsp_ic1
                self.ddsp_ic2 = _F32x8(2.0) * v2 - self.ddsp_ic2
                ddsp_out = (v1 * self.ddsp_gains).reduce_add() * Float32(0.35)
            out = (rumble * Float32(0.55) + y0.reduce_add() * Float32(0.30) + ddsp_out) * self.cur_gain
        else:
            # FOLEY_MODE_SCRAPE: bandpass pink friction + Hertzian slip-stick grain pulses + modal body + 8-band DDSP noise
            var p = self.pink.next()
            self.grain_phase += self.grain_rate / self.sample_rate
            var grain = Float32(0.0)
            if self.grain_phase >= Float32(1.0):
                self.grain_phase -= floor(self.grain_phase)
                grain = hash_white_noise(self.seed + self.age_samples * 13 + 3) * Float32(0.75)
            _ = self.filter_bp.process(p + grain * Float32(0.55))
            var friction = self.filter_bp.bp
            var y0 = self.body_c1 * self.body_y1 - self.body_c2 * self.body_y2 + self.body_g * SIMD[DType.float32, 4](friction * Float32(0.45))
            self.body_y2 = self.body_y1
            self.body_y1 = y0
            var ddsp_out = Float32(0.0)
            if self.ddsp_active:
                var v0 = _F32x8(p + grain * Float32(0.55))
                var v3 = v0 - self.ddsp_ic2
                var v1 = self.ddsp_a1 * self.ddsp_ic1 + self.ddsp_a2 * v3
                var v2 = self.ddsp_ic2 + self.ddsp_a2 * self.ddsp_ic1 + self.ddsp_a3 * v3
                self.ddsp_ic1 = _F32x8(2.0) * v1 - self.ddsp_ic1
                self.ddsp_ic2 = _F32x8(2.0) * v2 - self.ddsp_ic2
                ddsp_out = (v1 * self.ddsp_gains).reduce_add() * Float32(0.42)
            out = (friction * Float32(0.65) + y0.reduce_add() * Float32(0.28) + ddsp_out) * self.cur_gain

        self.age_samples += 1
        if not isfinite(out):
            self.active = False
            return Float32(0.0)
        if self.hold_samples <= 0 and self.cur_gain < Float32(1.0e-4):
            self.active = False
        return out


struct ModalFoleyBank(Copyable, Movable):
    """Fixed-capacity SIMD8 modal impact + continuous scrape/roll/splash foley bank.

    Provides energy-conserving voice stealing, deterministic seeding, and zero-WAV
    procedural rendering directly from physics `CachedContact` / `PhysicsEvent` data.
    """
    var sample_rate: Float32
    var impact_voices: Array[ModalVoice8, FOLEY_MAX_IMPACT_VOICES]
    var cont_voices: Array[ContinuousFoleyVoice, FOLEY_MAX_CONTINUOUS_VOICES]
    var master_gain: Float32
    var seed: UInt64
    var trigger_count: Int
    var stolen_count: Int
    var energy_norm: Float32
    # Fixed-capacity runtime `.flfoley` / DDSP preset table (`material_id >= FOLEY_MAT_COUNT`)
    var custom_presets: Array[ModalMaterialPreset, FOLEY_MAX_CUSTOM_PRESETS]
    var custom_ddsp_bands: Array[_F32x8, FOLEY_MAX_CUSTOM_PRESETS]
    var custom_ddsp_decay: Array[Float32, FOLEY_MAX_CUSTOM_PRESETS]
    var custom_count: Int

    def __init__(out self, sample_rate: Float32 = 48000.0, seed: UInt64 = 0x517CC1B727220A95):
        var sr = _clamp_f32(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.impact_voices = Array[ModalVoice8, FOLEY_MAX_IMPACT_VOICES](fill=ModalVoice8())
        self.cont_voices = Array[ContinuousFoleyVoice, FOLEY_MAX_CONTINUOUS_VOICES](
            fill=ContinuousFoleyVoice(sr)
        )
        self.master_gain = 0.85
        self.seed = seed if seed != 0 else UInt64(0x517CC1B727220A95)
        self.trigger_count = 0
        self.stolen_count = 0
        self.energy_norm = 1.0
        self.custom_presets = Array[ModalMaterialPreset, FOLEY_MAX_CUSTOM_PRESETS](
            fill=modal_material_preset(FOLEY_MAT_WOOD)
        )
        self.custom_ddsp_bands = Array[_F32x8, FOLEY_MAX_CUSTOM_PRESETS](fill=_F32x8(0.0))
        self.custom_ddsp_decay = Array[Float32, FOLEY_MAX_CUSTOM_PRESETS](fill=Float32(0.065))
        self.custom_count = 0

    def register_foley_asset(mut self, asset: FoleyMaterialAsset) -> Int:
        """Registers a `.flfoley` / `diff_audio`-fitted material for live zero-WAV runtime synthesis.
        Returns a `material_id >= FOLEY_MAT_COUNT` usable in `trigger_impact` & `ACMD_FOLEY_IMPACT`."""
        var idx = self.custom_count if self.custom_count < FOLEY_MAX_CUSTOM_PRESETS else (FOLEY_MAX_CUSTOM_PRESETS - 1)
        var mid = FOLEY_MAT_COUNT + idx
        var p = asset.preset
        p.material_id = mid
        self.custom_presets[idx] = p
        self.custom_ddsp_bands[idx] = asset.noise_bands
        self.custom_ddsp_decay[idx] = max(Float32(0.008), asset.noise_decay_sec)
        if self.custom_count < FOLEY_MAX_CUSTOM_PRESETS:
            self.custom_count += 1
        return mid

    def register_foley_asset_at(mut self, material_id: Int, asset: FoleyMaterialAsset) -> Int:
        """Installs a `.flfoley` asset at an explicit caller-allocated `material_id >= FOLEY_MAT_COUNT`."""
        var idx = material_id - FOLEY_MAT_COUNT
        if idx < 0 or idx >= FOLEY_MAX_CUSTOM_PRESETS:
            return self.register_foley_asset(asset)
        var p = asset.preset
        p.material_id = material_id
        self.custom_presets[idx] = p
        self.custom_ddsp_bands[idx] = asset.noise_bands
        self.custom_ddsp_decay[idx] = max(Float32(0.008), asset.noise_decay_sec)
        if idx + 1 > self.custom_count:
            self.custom_count = idx + 1
        return material_id

    def set_impact_spatial(
        mut self,
        slot: Int,
        world_pos: Vec3,
        has_world_pos: Bool = True,
        occlusion_gain: Float32 = 1.0,
        occlusion_cutoff_hz: Float32 = 20000.0,
    ):
        if slot < 0 or slot >= FOLEY_MAX_IMPACT_VOICES:
            return
        self.impact_voices[slot].has_world_pos = has_world_pos
        self.impact_voices[slot].world_pos = world_pos
        self.impact_voices[slot].occlusion_gain = _clamp_f32(occlusion_gain, 0.01, 1.0, 1.0)
        self.impact_voices[slot].occlusion_cutoff_hz = _clamp_f32(occlusion_cutoff_hz, 180.0, 20000.0, 20000.0)

    def set_cont_spatial(
        mut self,
        slot: Int,
        world_pos: Vec3,
        has_world_pos: Bool = True,
        occlusion_gain: Float32 = 1.0,
        occlusion_cutoff_hz: Float32 = 20000.0,
    ):
        if slot < 0 or slot >= FOLEY_MAX_CONTINUOUS_VOICES:
            return
        self.cont_voices[slot].has_world_pos = has_world_pos
        self.cont_voices[slot].world_pos = world_pos
        self.cont_voices[slot].occlusion_gain = _clamp_f32(occlusion_gain, 0.01, 1.0, 1.0)
        self.cont_voices[slot].occlusion_cutoff_hz = _clamp_f32(occlusion_cutoff_hz, 180.0, 20000.0, 20000.0)

    def reset(mut self):
        for i in range(FOLEY_MAX_IMPACT_VOICES):
            self.impact_voices[i] = ModalVoice8()
        for i in range(FOLEY_MAX_CONTINUOUS_VOICES):
            self.cont_voices[i] = ContinuousFoleyVoice(self.sample_rate)
        self.trigger_count = 0
        self.stolen_count = 0
        self.energy_norm = 1.0

    def active_impact_count(self) -> Int:
        var n = 0
        for i in range(FOLEY_MAX_IMPACT_VOICES):
            if self.impact_voices[i].active:
                n += 1
        return n

    def active_continuous_count(self) -> Int:
        var n = 0
        for i in range(FOLEY_MAX_CONTINUOUS_VOICES):
            if self.cont_voices[i].active:
                n += 1
        return n

    def _next_seed(mut self, tag: UInt64) -> Int:
        self.seed = _mix_seed_u64(self.seed, tag + UInt64(self.trigger_count))
        return Int(self.seed & UInt64(0x7FFFFFFF))

    def trigger_impact(
        mut self,
        material_id: Int,
        impulse: Float32,
        speed: Float32 = 2.0,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
        other_material_id: Int = -1,
        pair_key: UInt64 = 0,
    ) -> Int:
        """Triggers a SIMD8 modal impact voice with energy-conserving voice stealing."""
        var imp = _clamp_f32(impulse, 0.0, 500.0, 0.0)
        var spd = _clamp_f32(speed, 0.0, 120.0, 0.0)
        if imp <= Float32(1.0e-4) and spd <= Float32(1.0e-3):
            return -1

        var candidate_energy = min(
            Float32(1.35),
            _clamp_f32(sqrt(max(Float32(0.0), imp * Float32(0.18) + spd * Float32(0.12))), 0.05, 2.5, 0.5) * Float32(0.62),
        )

        # 1. Pick first inactive slot
        var slot = -1
        for i in range(FOLEY_MAX_IMPACT_VOICES):
            if not self.impact_voices[i].active:
                slot = i
                break

        # 2. Energy-conserving voice stealing if all slots are busy
        if slot < 0:
            var min_idx = 0
            var min_e = self.impact_voices[0].energy
            for i in range(1, FOLEY_MAX_IMPACT_VOICES):
                if self.impact_voices[i].energy < min_e:
                    min_e = self.impact_voices[i].energy
                    min_idx = i
            if candidate_energy < min_e * Float32(0.85):
                # Drop quieter impact when louder voices already saturate the bank
                return -1
            slot = min_idx
            self.stolen_count += 1

        var s = self._next_seed(pair_key ^ UInt64(material_id + 1))
        var custom_idx = material_id - FOLEY_MAT_COUNT
        if custom_idx >= 0 and custom_idx < self.custom_count:
            self.impact_voices[slot].trigger_preset(
                self.custom_presets[custom_idx],
                imp,
                spd,
                mass_kg,
                pan,
                self.sample_rate,
                s,
                other_material_id,
                pair_key,
            )
            self.impact_voices[slot].configure_ddsp_noise(
                self.custom_ddsp_bands[custom_idx],
                self.custom_ddsp_decay[custom_idx],
                self.sample_rate,
            )
        else:
            self.impact_voices[slot].trigger(
                material_id,
                imp,
                spd,
                mass_kg,
                pan,
                self.sample_rate,
                s,
                other_material_id,
                pair_key,
            )
        self.trigger_count += 1
        return slot

    def trigger_impact_preset(
        mut self,
        preset: ModalMaterialPreset,
        impulse: Float32,
        speed: Float32 = 2.0,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
        other_material_id: Int = -1,
        pair_key: UInt64 = 0,
    ) -> Int:
        """Triggers a SIMD8 modal impact voice using a custom `.flfoley` `ModalMaterialPreset`."""
        var imp = _clamp_f32(impulse, 0.0, 500.0, 0.0)
        var spd = _clamp_f32(speed, 0.0, 120.0, 0.0)
        if imp <= Float32(1.0e-4) and spd <= Float32(1.0e-3):
            return -1
        var slot = -1
        for i in range(FOLEY_MAX_IMPACT_VOICES):
            if not self.impact_voices[i].active:
                slot = i
                break
        if slot < 0:
            var min_idx = 0
            var min_e = self.impact_voices[0].energy
            for i in range(1, FOLEY_MAX_IMPACT_VOICES):
                if self.impact_voices[i].energy < min_e:
                    min_e = self.impact_voices[i].energy
                    min_idx = i
            slot = min_idx
            self.stolen_count += 1
        var s = self._next_seed(pair_key ^ UInt64(preset.material_id + 17))
        self.impact_voices[slot].trigger_preset(
            preset, imp, spd, mass_kg, pan, self.sample_rate, s, other_material_id, pair_key
        )
        self.trigger_count += 1
        return slot

    def _find_or_alloc_cont_slot(mut self, contact_key: UInt64, mode: Int) -> Int:
        var free_slot = -1
        var quiet_slot = 0
        var quiet_gain = self.cont_voices[0].cur_gain
        for i in range(FOLEY_MAX_CONTINUOUS_VOICES):
            if self.cont_voices[i].active:
                if self.cont_voices[i].contact_key == contact_key and self.cont_voices[i].mode == mode:
                    return i
                if self.cont_voices[i].cur_gain < quiet_gain:
                    quiet_gain = self.cont_voices[i].cur_gain
                    quiet_slot = i
            elif free_slot < 0:
                free_slot = i
        if free_slot >= 0:
            return free_slot
        self.stolen_count += 1
        return quiet_slot

    def update_scrape(
        mut self,
        contact_key: UInt64,
        material_id: Int,
        normal_impulse: Float32,
        slide_speed: Float32,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
    ) -> Int:
        """Creates or updates a continuous tangential friction scraping voice, resolving custom `.flfoley` presets + 8-band DDSP noise."""
        if not isfinite(slide_speed) or abs(slide_speed) < Float32(0.05):
            return -1
        var slot = self._find_or_alloc_cont_slot(contact_key, FOLEY_MODE_SCRAPE)
        var s = self._next_seed(contact_key ^ UInt64(0x5CA9E))
        var custom_idx = material_id - FOLEY_MAT_COUNT
        if custom_idx >= 0 and custom_idx < self.custom_count:
            self.cont_voices[slot].update_scrape_preset(
                contact_key,
                self.custom_presets[custom_idx],
                normal_impulse,
                abs(slide_speed),
                mass_kg,
                pan,
                s,
                self.custom_ddsp_bands[custom_idx],
                True,
            )
        else:
            self.cont_voices[slot].update_scrape(
                contact_key, material_id, normal_impulse, abs(slide_speed), mass_kg, pan, s
            )
        self.trigger_count += 1
        return slot

    def update_roll(
        mut self,
        contact_key: UInt64,
        material_id: Int,
        normal_impulse: Float32,
        angular_vel: Float32,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
    ) -> Int:
        """Creates or updates a continuous rolling rumble/micro-impact voice, resolving custom `.flfoley` presets + 8-band DDSP noise."""
        if not isfinite(angular_vel) or abs(angular_vel) < Float32(0.15):
            return -1
        var slot = self._find_or_alloc_cont_slot(contact_key, FOLEY_MODE_ROLL)
        var s = self._next_seed(contact_key ^ UInt64(0x9011))
        var custom_idx = material_id - FOLEY_MAT_COUNT
        if custom_idx >= 0 and custom_idx < self.custom_count:
            self.cont_voices[slot].update_roll_preset(
                contact_key,
                self.custom_presets[custom_idx],
                normal_impulse,
                abs(angular_vel),
                mass_kg,
                pan,
                s,
                self.custom_ddsp_bands[custom_idx],
                True,
            )
        else:
            self.cont_voices[slot].update_roll(
                contact_key, material_id, normal_impulse, abs(angular_vel), mass_kg, pan, s
            )
        self.trigger_count += 1
        return slot

    def trigger_splash(
        mut self,
        impulse: Float32,
        entry_speed: Float32 = 3.0,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
        pair_key: UInt64 = 0,
    ) -> Int:
        """Triggers a Minnaert-bubble + turbulent spray water splash voice."""
        var imp = _clamp_f32(impulse, 0.0, 400.0, 0.0)
        var spd = _clamp_f32(entry_speed, 0.0, 60.0, 0.0)
        if imp <= Float32(0.01) and spd <= Float32(0.05):
            return -1
        var slot = self._find_or_alloc_cont_slot(pair_key ^ UInt64(self.trigger_count + 1), FOLEY_MODE_SPLASH)
        var s = self._next_seed(pair_key ^ UInt64(0x591A54))
        self.cont_voices[slot].trigger_splash(pair_key, imp, spd, mass_kg, pan, s)
        self.trigger_count += 1
        return slot

    def process_cached_contact(
        mut self,
        contact: CachedContact,
        material_id: Int,
        rel_tangent_speed: Float32,
        roll_angular_vel: Float32 = 0.0,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
        other_material_id: Int = -1,
    ) -> Int:
        """Routes a persistent `CachedContact` into impact (age 0), scrape, and/or roll voices."""
        var key = _mix_seed_u64(UInt64(contact.id), UInt64(contact.a * 73856093 ^ contact.b * 19349663))
        var triggered = 0
        var tangent_imp = contact.tangent.length()
        var norm_imp = max(Float32(0.0), contact.impulse)

        # Fresh high-impulse contact -> transient modal impact
        if contact.ticks == 0 and norm_imp > Float32(0.25):
            var est_speed = max(Float32(0.5), norm_imp / max(Float32(0.2), mass_kg))
            if self.trigger_impact(material_id, norm_imp, est_speed, mass_kg, pan, other_material_id, key) >= 0:
                triggered += 1

        # Tangential sliding / friction -> scrape
        var eff_slide = max(abs(rel_tangent_speed), tangent_imp * Float32(0.65))
        if eff_slide >= Float32(0.12) and (norm_imp > Float32(0.02) or tangent_imp > Float32(0.02)):
            if self.update_scrape(key, material_id, max(norm_imp, tangent_imp), eff_slide, mass_kg, pan) >= 0:
                triggered += 1

        # Angular rolling -> roll
        if abs(roll_angular_vel) >= Float32(0.25) and norm_imp > Float32(0.02):
            if self.update_roll(key, material_id, norm_imp, roll_angular_vel, mass_kg, pan) >= 0:
                triggered += 1

        return triggered

    def process_physics_event(
        mut self,
        ev: PhysicsEvent,
        material_id: Int,
        mass_kg: Float32 = 1.0,
        pan: Float32 = 0.0,
        other_material_id: Int = -1,
    ) -> Int:
        """Converts `EVENT_HIT`, `EVENT_WATER_ENTER`, or `EVENT_JOINT_BREAK` into foley voices."""
        var pair_key = _mix_seed_u64(UInt64(ev.a), UInt64(ev.b))
        if ev.kind == EVENT_WATER_ENTER:
            return self.trigger_splash(ev.impulse, ev.speed, mass_kg, pan, pair_key)
        if ev.kind == EVENT_HIT:
            return self.trigger_impact(material_id, ev.impulse, ev.speed, mass_kg, pan, other_material_id, pair_key)
        if ev.kind == EVENT_JOINT_BREAK:
            # Joint snap -> crisp high-hardness double impulse
            var imp = max(Float32(2.5), ev.impulse)
            return self.trigger_impact(material_id, imp, max(Float32(4.0), ev.speed), mass_kg * Float32(0.6), pan, other_material_id, pair_key)
        return -1

    @always_inline
    def render_sample(mut self) -> Tuple[Float32, Float32]:
        """Renders one stereo foley sample with energy-conserving gain normalization."""
        var acc_l = Float32(0.0)
        var acc_r = Float32(0.0)
        var active_n = 0

        for i in range(FOLEY_MAX_IMPACT_VOICES):
            if self.impact_voices[i].active:
                var s = self.impact_voices[i].step()
                acc_l += s * self.impact_voices[i].pan_l
                acc_r += s * self.impact_voices[i].pan_r
                active_n += 1

        for i in range(FOLEY_MAX_CONTINUOUS_VOICES):
            if self.cont_voices[i].active:
                var s = self.cont_voices[i].step()
                acc_l += s * self.cont_voices[i].pan_l
                acc_r += s * self.cont_voices[i].pan_r
                active_n += 1

        # Smooth energy-conserving polyphony scaling (`1 / sqrt(max(1, N/2))`) prevents rubble overload
        var target_norm = Float32(1.0) / sqrt(max(Float32(1.0), Float32(active_n) * Float32(0.5)))
        self.energy_norm += (target_norm - self.energy_norm) * Float32(0.01)

        var scale = self.master_gain * self.energy_norm
        var out_l = soft_clip_tanh(acc_l * scale)
        var out_r = soft_clip_tanh(acc_r * scale)
        return (out_l, out_r)

    def render_block(mut self, mut out_l: List[Float32], mut out_r: List[Float32], frames: Int):
        var n = max(0, frames)
        if len(out_l) < n:
            out_l.resize(n, 0.0)
        if len(out_r) < n:
            out_r.resize(n, 0.0)
        for f in range(n):
            var lr = self.render_sample()
            out_l[f] = lr[0]
            out_r[f] = lr[1]

    def render_interleaved(mut self, mut out_lr: List[Float32], frames: Int, additive: Bool = False):
        var n = max(0, frames)
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, 0.0)
        for f in range(n):
            var lr = self.render_sample()
            if additive:
                out_lr[f * 2] += lr[0]
                out_lr[f * 2 + 1] += lr[1]
            else:
                out_lr[f * 2] = lr[0]
                out_lr[f * 2 + 1] = lr[1]


@fieldwise_init
struct _PairCooldown(Copyable, ImplicitlyCopyable, Movable):
    var pair_key: UInt64
    var cooldown_sec: Float32

    def __init__(out self):
        self.pair_key = 0
        self.cooldown_sec = 0.0


@fieldwise_init
struct _BodyFoleyProfile(Copyable, ImplicitlyCopyable, Movable):
    var body_id: Int
    var material_id: Int
    var mass_kg: Float32
    var used: Bool

    def __init__(out self):
        self.body_id = -1
        self.material_id = FOLEY_MAT_WOOD
        self.mass_kg = 1.0
        self.used = False


struct FoleySynthesizer(Copyable, Movable):
    """High-level zero-WAV physics foley synthesizer with body material profiles
    and deterministic per-pair impact cooldown gating."""
    var bank: ModalFoleyBank
    var cooldowns: Array[_PairCooldown, FOLEY_MAX_COOLDOWNS]
    var profiles: Array[_BodyFoleyProfile, FOLEY_MAX_BODY_PROFILES]
    var impact_cooldown_sec: Float32

    def __init__(out self, sample_rate: Float32 = 48000.0, seed: UInt64 = 0x517CC1B727220A95):
        self.bank = ModalFoleyBank(sample_rate, seed)
        self.cooldowns = Array[_PairCooldown, FOLEY_MAX_COOLDOWNS](fill=_PairCooldown())
        self.profiles = Array[_BodyFoleyProfile, FOLEY_MAX_BODY_PROFILES](fill=_BodyFoleyProfile())
        self.impact_cooldown_sec = 0.045

    def register_foley_asset(mut self, asset: FoleyMaterialAsset) -> Int:
        """Registers a `.flfoley` / 8-band DDSP material preset on the underlying bank."""
        return self.bank.register_foley_asset(asset)

    def set_body_profile(mut self, body_id: Int, material_id: Int, mass_kg: Float32 = 1.0):
        var slot = -1
        for i in range(FOLEY_MAX_BODY_PROFILES):
            if self.profiles[i].used and self.profiles[i].body_id == body_id:
                slot = i
                break
            if not self.profiles[i].used and slot < 0:
                slot = i
        if slot < 0:
            slot = abs(body_id) % FOLEY_MAX_BODY_PROFILES
        var max_mat = FOLEY_MAT_COUNT + FOLEY_MAX_CUSTOM_PRESETS - 1
        self.profiles[slot] = _BodyFoleyProfile(
            body_id,
            max(0, min(max_mat, material_id)),
            _clamp_f32(mass_kg, 0.05, 500.0, 1.0),
            True,
        )

    def get_body_material(self, body_id: Int, fallback: Int = FOLEY_MAT_WOOD) -> Int:
        for i in range(FOLEY_MAX_BODY_PROFILES):
            if self.profiles[i].used and self.profiles[i].body_id == body_id:
                return self.profiles[i].material_id
        return fallback

    def get_body_mass(self, body_id: Int, fallback: Float32 = 1.0) -> Float32:
        for i in range(FOLEY_MAX_BODY_PROFILES):
            if self.profiles[i].used and self.profiles[i].body_id == body_id:
                return self.profiles[i].mass_kg
        return fallback

    def tick_cooldowns(mut self, dt_sec: Float32):
        var dt = _clamp_f32(dt_sec, 0.0, 1.0, 0.0)
        for i in range(FOLEY_MAX_COOLDOWNS):
            if self.cooldowns[i].cooldown_sec > Float32(0.0):
                self.cooldowns[i].cooldown_sec = max(Float32(0.0), self.cooldowns[i].cooldown_sec - dt)

    def _allow_pair_impact(mut self, pair_key: UInt64) -> Bool:
        var free_slot = -1
        for i in range(FOLEY_MAX_COOLDOWNS):
            if self.cooldowns[i].cooldown_sec > Float32(0.0) and self.cooldowns[i].pair_key == pair_key:
                return False
            if self.cooldowns[i].cooldown_sec <= Float32(0.0) and free_slot < 0:
                free_slot = i
        var slot = free_slot if free_slot >= 0 else Int(pair_key % UInt64(FOLEY_MAX_COOLDOWNS))
        self.cooldowns[slot] = _PairCooldown(pair_key, self.impact_cooldown_sec)
        return True

    def ingest_event(mut self, ev: PhysicsEvent, pan: Float32 = 0.0) -> Int:
        var mat_a = self.get_body_material(ev.a, FOLEY_MAT_WOOD)
        var mat_b = self.get_body_material(ev.b, -1)
        var mass_a = self.get_body_mass(ev.a, 1.0)
        if ev.kind == EVENT_HIT:
            var pk = _mix_seed_u64(UInt64(ev.a), UInt64(ev.b))
            if not self._allow_pair_impact(pk):
                return -1
        return self.bank.process_physics_event(ev, mat_a, mass_a, pan, mat_b)

    def ingest_contact(
        mut self,
        contact: CachedContact,
        rel_tangent_speed: Float32,
        roll_angular_vel: Float32 = 0.0,
        pan: Float32 = 0.0,
    ) -> Int:
        var mat_a = self.get_body_material(contact.a, FOLEY_MAT_WOOD)
        var mat_b = self.get_body_material(contact.b, -1)
        var mass_a = self.get_body_mass(contact.a, 1.0)
        return self.bank.process_cached_contact(
            contact, mat_a, rel_tangent_speed, roll_angular_vel, mass_a, pan, mat_b
        )

    def render_stereo(mut self, mut out_lr: List[Float32], frames: Int, additive: Bool = False):
        self.bank.render_interleaved(out_lr, frames, additive)


# ==============================================================================
# `.flfoley` Procedural Material Asset (Modal + 8-Band DDSP Noise + Scrape)
# ==============================================================================

comptime FLFOLEY_MAGIC_0: UInt8 = 70  # 'F'
comptime FLFOLEY_MAGIC_1: UInt8 = 76  # 'L'
comptime FLFOLEY_MAGIC_2: UInt8 = 70  # 'F'
comptime FLFOLEY_MAGIC_3: UInt8 = 76  # 'L'
comptime FLFOLEY_BIN_VERSION: UInt32 = 1


@always_inline
def _ddsp_band_hz(band: Int) -> Float32:
    if band == 0:
        return Float32(180.0)
    if band == 1:
        return Float32(360.0)
    if band == 2:
        return Float32(720.0)
    if band == 3:
        return Float32(1440.0)
    if band == 4:
        return Float32(2880.0)
    if band == 5:
        return Float32(4800.0)
    if band == 6:
        return Float32(7600.0)
    return Float32(11520.0)


@fieldwise_init
struct FoleyMaterialAsset(Copyable, Movable):
    """Serializable `.flfoley` procedural foley material (8-mode modal + 8-band DDSP noise + scrape).

    Bridges `flint.ml.diff_audio` fitted recipes directly into `flint.audio.foley`,
    `flint.audio.design.SoundBank`, and spatial `AudioServer` without importing `flint.ml`
    inside `src/flint/audio/`.
    """

    var name: String
    var preset: ModalMaterialPreset
    var noise_bands: _F32x8
    var noise_attack_sec: Float32
    var noise_decay_sec: Float32
    var valid: Bool

    def __init__(out self, name: String = "wood", material_id: Int = FOLEY_MAT_WOOD):
        self.name = name
        self.preset = modal_material_preset(material_id)
        self.noise_bands = _F32x8(0.08, 0.08, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01)
        self.noise_attack_sec = Float32(0.004)
        self.noise_decay_sec = Float32(0.065)
        self.valid = True


def _flfoley_fmt_f3(v: Float32) -> String:
    var fv = v if isfinite(v) else Float32(0.0)
    var neg = fv < Float32(0.0)
    var av = abs(fv)
    var scaled = Int(av * Float32(1000.0) + Float32(0.5))
    var whole = scaled // 1000
    var frac = scaled % 1000
    var s = String("-") if neg and scaled > 0 else String("")
    s += String(whole) + "."
    if frac < 100:
        s += "0"
    if frac < 10:
        s += "0"
    s += String(frac)
    return s


def save_flfoley_json(asset: FoleyMaterialAsset) -> String:
    """Serializes a `FoleyMaterialAsset` into compact `<1 KB` `.flfoley` JSON."""
    var p = asset.preset
    var s = String('{"n":"') + asset.name + '","m":' + String(p.material_id)
    s += ',"f0":' + _flfoley_fmt_f3(p.base_freq_hz)
    s += ',"r":['
    for i in range(8):
        if i > 0:
            s += ","
        s += _flfoley_fmt_f3(p.mode_ratios[i])
    s += '],"d":['
    for i in range(8):
        if i > 0:
            s += ","
        s += _flfoley_fmt_f3(p.base_decay_sec * p.mode_decays[i])
    s += '],"g":['
    for i in range(8):
        if i > 0:
            s += ","
        s += _flfoley_fmt_f3(p.mode_gains[i])
    s += '],"h":' + _flfoley_fmt_f3(p.hardness)
    s += ',"nb":['
    for i in range(8):
        if i > 0:
            s += ","
        s += _flfoley_fmt_f3(asset.noise_bands[i])
    s += '],"na":' + _flfoley_fmt_f3(asset.noise_attack_sec)
    s += ',"nd":' + _flfoley_fmt_f3(asset.noise_decay_sec)
    s += ',"sc":' + _flfoley_fmt_f3(p.scrape_center_hz)
    s += ',"sq":' + _flfoley_fmt_f3(p.scrape_q)
    s += ',"sr":' + _flfoley_fmt_f3(p.scrape_roughness)
    s += ',"sg":' + _flfoley_fmt_f3(p.scrape_gain)
    s += ',"rm":' + _flfoley_fmt_f3(p.ref_mass_kg) + "}"
    return s


def load_flfoley_json(text: String) -> FoleyMaterialAsset:
    """Deserializes `.flfoley` JSON (also compatible with `ModalMaterialRecipe.to_json()`)."""
    var out = FoleyMaterialAsset("invalid", FOLEY_MAT_WOOD)
    out.valid = False
    var raw = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        raw.append(b)
    var doc = parse_json(raw)
    if not doc.valid or doc.root < 0:
        return out^
    var root = doc.root
    out.name = doc.text(doc.object_get(root, "n"), "fitted_foley")
    var mid = doc.integer(doc.object_get(root, "m"), FOLEY_MAT_CERAMIC)
    var base_p = modal_material_preset(mid)
    base_p.base_freq_hz = _clamp_f32(Float32(doc.number(doc.object_get(root, "f0"), Float64(base_p.base_freq_hz))), 30.0, 12000.0, 440.0)
    base_p.hardness = _clamp_f32(Float32(doc.number(doc.object_get(root, "h"), Float64(base_p.hardness))), 0.01, 1.0, 0.7)
    base_p.scrape_center_hz = _clamp_f32(Float32(doc.number(doc.object_get(root, "sc"), Float64(base_p.scrape_center_hz))), 120.0, 12000.0, 2200.0)
    base_p.scrape_q = _clamp_f32(Float32(doc.number(doc.object_get(root, "sq"), Float64(base_p.scrape_q))), 0.4, 12.0, 2.0)
    base_p.scrape_roughness = _clamp_f32(Float32(doc.number(doc.object_get(root, "sr"), Float64(base_p.scrape_roughness))), 0.0, 1.0, 0.45)
    base_p.scrape_gain = _clamp_f32(Float32(doc.number(doc.object_get(root, "sg"), Float64(base_p.scrape_gain))), 0.0, 2.0, 0.25)
    base_p.ref_mass_kg = _clamp_f32(Float32(doc.number(doc.object_get(root, "rm"), Float64(base_p.ref_mass_kg))), 0.05, 500.0, 1.0)
    var rr = doc.object_get(root, "r")
    if rr >= 0:
        for i in range(min(8, doc.array_size(rr))):
            base_p.mode_ratios[i] = _clamp_f32(Float32(doc.number(doc.at(rr, i), Float64(base_p.mode_ratios[i]))), 0.2, 24.0, 1.0)
    var dd = doc.object_get(root, "d")
    if dd >= 0 and doc.array_size(dd) > 0:
        var max_d = Float32(0.015)
        var raw_d = _F32x8(0.15)
        for i in range(min(8, doc.array_size(dd))):
            var dv = _clamp_f32(Float32(doc.number(doc.at(dd, i), 0.2)), 0.005, 4.0, 0.2)
            raw_d[i] = dv
            if dv > max_d:
                max_d = dv
        base_p.base_decay_sec = max_d
        base_p.mode_decays = raw_d / _F32x8(max_d)
    var gg = doc.object_get(root, "g")
    if gg >= 0:
        for i in range(min(8, doc.array_size(gg))):
            base_p.mode_gains[i] = _clamp_f32(Float32(doc.number(doc.at(gg, i), 0.5)), 0.0, 4.0, 0.5)
    var nb = doc.object_get(root, "nb")
    if nb >= 0:
        for i in range(min(8, doc.array_size(nb))):
            out.noise_bands[i] = _clamp_f32(Float32(doc.number(doc.at(nb, i), 0.04)), 0.0, 2.0, 0.04)
    out.noise_attack_sec = _clamp_f32(Float32(doc.number(doc.object_get(root, "na"), 0.005)), 0.0005, 0.5, 0.005)
    out.noise_decay_sec = _clamp_f32(Float32(doc.number(doc.object_get(root, "nd"), 0.08)), 0.005, 2.0, 0.08)
    out.preset = base_p
    out.valid = True
    return out^


@always_inline
def _flfoley_push_u32(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _flfoley_push_f32(mut buf: List[UInt8], v: Float32):
    _flfoley_push_u32(buf, bitcast[DType.uint32](v))


@always_inline
def _flfoley_read_u32(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


@always_inline
def _flfoley_read_f32(data: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_flfoley_read_u32(data, off))


def encode_flfoley_bin(asset: FoleyMaterialAsset) -> List[UInt8]:
    """Encodes a `FoleyMaterialAsset` into a compact binary `FLFL` v1 blob (~200 bytes)."""
    var name_bytes = asset.name.as_bytes()
    var nlen = min(255, len(name_bytes))
    var out = List[UInt8](capacity=256)
    out.append(FLFOLEY_MAGIC_0)
    out.append(FLFOLEY_MAGIC_1)
    out.append(FLFOLEY_MAGIC_2)
    out.append(FLFOLEY_MAGIC_3)
    _flfoley_push_u32(out, FLFOLEY_BIN_VERSION)
    _flfoley_push_u32(out, UInt32(max(0, asset.preset.material_id)))
    _flfoley_push_u32(out, UInt32(nlen))
    for i in range(nlen):
        out.append(name_bytes[i])
    var p = asset.preset
    _flfoley_push_f32(out, p.base_freq_hz)
    _flfoley_push_f32(out, p.base_decay_sec)
    _flfoley_push_f32(out, p.hardness)
    _flfoley_push_f32(out, p.scrape_center_hz)
    _flfoley_push_f32(out, p.scrape_q)
    _flfoley_push_f32(out, p.scrape_roughness)
    _flfoley_push_f32(out, p.scrape_gain)
    _flfoley_push_f32(out, p.roll_rumble_hz)
    _flfoley_push_f32(out, p.roll_grain_rate)
    _flfoley_push_f32(out, p.roll_gain)
    _flfoley_push_f32(out, p.ref_mass_kg)
    _flfoley_push_f32(out, asset.noise_attack_sec)
    _flfoley_push_f32(out, asset.noise_decay_sec)
    for i in range(8):
        _flfoley_push_f32(out, p.mode_ratios[i])
    for i in range(8):
        _flfoley_push_f32(out, p.mode_gains[i])
    for i in range(8):
        _flfoley_push_f32(out, p.mode_decays[i])
    for i in range(8):
        _flfoley_push_f32(out, asset.noise_bands[i])
    return out^


def decode_flfoley_bin(data: List[UInt8]) -> FoleyMaterialAsset:
    """Decodes a binary `FLFL` v1 `.flfoley` blob."""
    var out = FoleyMaterialAsset("invalid", FOLEY_MAT_WOOD)
    out.valid = False
    if len(data) < 16:
        return out^
    if (
        data[0] != FLFOLEY_MAGIC_0
        or data[1] != FLFOLEY_MAGIC_1
        or data[2] != FLFOLEY_MAGIC_2
        or data[3] != FLFOLEY_MAGIC_3
    ):
        return out^
    var ver = _flfoley_read_u32(data, 4)
    if ver != FLFOLEY_BIN_VERSION:
        return out^
    var mid = Int(_flfoley_read_u32(data, 8))
    var nlen = Int(_flfoley_read_u32(data, 12))
    var payload_off = 16 + nlen
    if nlen < 0 or payload_off + (13 + 32) * 4 > len(data):
        return out^
    var nb = List[UInt8](capacity=nlen)
    for i in range(nlen):
        nb.append(data[16 + i])
    out.name = String(unsafe_from_utf8=nb)
    var p = modal_material_preset(mid)
    var o = payload_off
    p.base_freq_hz = _clamp_f32(_flfoley_read_f32(data, o), 30.0, 12000.0, 440.0)
    o += 4
    p.base_decay_sec = _clamp_f32(_flfoley_read_f32(data, o), 0.01, 4.0, 0.25)
    o += 4
    p.hardness = _clamp_f32(_flfoley_read_f32(data, o), 0.01, 1.0, 0.7)
    o += 4
    p.scrape_center_hz = _clamp_f32(_flfoley_read_f32(data, o), 120.0, 12000.0, 2200.0)
    o += 4
    p.scrape_q = _clamp_f32(_flfoley_read_f32(data, o), 0.4, 12.0, 2.0)
    o += 4
    p.scrape_roughness = _clamp_f32(_flfoley_read_f32(data, o), 0.0, 1.0, 0.45)
    o += 4
    p.scrape_gain = _clamp_f32(_flfoley_read_f32(data, o), 0.0, 2.0, 0.25)
    o += 4
    p.roll_rumble_hz = _clamp_f32(_flfoley_read_f32(data, o), 20.0, 2000.0, 120.0)
    o += 4
    p.roll_grain_rate = _clamp_f32(_flfoley_read_f32(data, o), 1.0, 200.0, 22.0)
    o += 4
    p.roll_gain = _clamp_f32(_flfoley_read_f32(data, o), 0.0, 2.0, 0.55)
    o += 4
    p.ref_mass_kg = _clamp_f32(_flfoley_read_f32(data, o), 0.05, 500.0, 1.0)
    o += 4
    out.noise_attack_sec = _clamp_f32(_flfoley_read_f32(data, o), 0.0005, 0.5, 0.005)
    o += 4
    out.noise_decay_sec = _clamp_f32(_flfoley_read_f32(data, o), 0.005, 2.0, 0.08)
    o += 4
    for i in range(8):
        p.mode_ratios[i] = _clamp_f32(_flfoley_read_f32(data, o), 0.2, 24.0, 1.0)
        o += 4
    for i in range(8):
        p.mode_gains[i] = _clamp_f32(_flfoley_read_f32(data, o), 0.0, 4.0, 0.5)
        o += 4
    for i in range(8):
        p.mode_decays[i] = _clamp_f32(_flfoley_read_f32(data, o), 0.01, 4.0, 0.5)
        o += 4
    for i in range(8):
        out.noise_bands[i] = _clamp_f32(_flfoley_read_f32(data, o), 0.0, 2.0, 0.04)
        o += 4
    out.preset = p
    out.valid = True
    return out^


def save_flfoley_file(path: String, asset: FoleyMaterialAsset, binary: Bool = False) -> Bool:
    """Writes a `.flfoley` asset file to disk (JSON by default, or compact `FLFL` binary)."""
    if binary:
        var bin = encode_flfoley_bin(asset)
        return write_bytes(path, bin)
    var js = save_flfoley_json(asset)
    var buf = List[UInt8](capacity=js.byte_length())
    for b in js.as_bytes():
        buf.append(b)
    return write_bytes(path, buf)


def load_flfoley_file(path: String) -> FoleyMaterialAsset:
    """Loads a `.flfoley` asset from disk, auto-detecting `FLFL` binary vs JSON."""
    var data = read_bytes(path)
    if (
        len(data) >= 4
        and data[0] == FLFOLEY_MAGIC_0
        and data[1] == FLFOLEY_MAGIC_1
        and data[2] == FLFOLEY_MAGIC_2
        and data[3] == FLFOLEY_MAGIC_3
    ):
        return decode_flfoley_bin(data)
    if len(data) == 0:
        var inv = FoleyMaterialAsset("missing", FOLEY_MAT_WOOD)
        inv.valid = False
        return inv^
    return load_flfoley_json(String(unsafe_from_utf8=data))


def synthesize_foley_asset_pcm16(
    asset: FoleyMaterialAsset,
    impulse: Float32 = 4.0,
    speed: Float32 = 3.0,
    mass_kg: Float32 = 1.0,
    duration_sec: Float32 = 0.65,
    sample_rate: Int = 48000,
    seed: Int = 1337,
) -> List[Int16]:
    """Renders a `.flfoley` `FoleyMaterialAsset` (SIMD8 modal body + 8-band DDSP filtered noise
    + resonant scrape friction residual) into mono PCM16 ready for spatial `AudioServer` playback."""
    var sr = max(8000, min(192000, sample_rate))
    var sr_f = Float32(sr)
    var frames = max(64, min(sr * 4, Int(_clamp_f32(duration_sec, 0.02, 4.0, 0.65) * sr_f)))
    var voice = ModalVoice8()
    voice.trigger_preset(asset.preset, impulse, speed, mass_kg, Float32(0.0), sr_f, seed)

    var band_svfs = Array[CytomicSVF, 8](fill=CytomicSVF())
    for b in range(8):
        band_svfs[b].set_params(min(sr_f * Float32(0.45), _ddsp_band_hz(b)), Float32(1.4), sr_f)
    var scrape_svf = CytomicSVF()
    scrape_svf.set_params(
        min(sr_f * Float32(0.45), max(Float32(120.0), asset.preset.scrape_center_hz)),
        max(Float32(0.5), asset.preset.scrape_q),
        sr_f,
    )
    var n_atk = max(Float32(0.0005), asset.noise_attack_sec)
    var n_dec = max(Float32(0.01), asset.noise_decay_sec)
    var scrape_scale = asset.preset.scrape_gain * (Float32(0.25) + Float32(0.75) * asset.preset.scrape_roughness)
    var inv_sr = Float32(1.0) / sr_f

    var out = List[Int16](capacity=frames)
    for i in range(frames):
        var t = Float32(i) * inv_sr
        var modal_s = voice.step()
        var w = hash_white_noise(seed * 97 + i * 13 + 7)
        var n_env = (Float32(1.0) - exp(-t / n_atk)) * exp(-t / n_dec)
        var ddsp_n = Float32(0.0)
        for b in range(8):
            var bg = asset.noise_bands[b]
            if bg > Float32(1e-4):
                _ = band_svfs[b].process(w)
                ddsp_n += band_svfs[b].bp * bg
        _ = scrape_svf.process(w)
        var scrape_s = scrape_svf.bp * scrape_scale * exp(-t / max(Float32(0.04), n_dec * Float32(1.5))) * Float32(0.18)
        var mixed = soft_clip_tanh(modal_s + ddsp_n * n_env * Float32(0.22) + scrape_s)
        var q = Int(max(Float32(-1.0), min(Float32(1.0), mixed)) * Float32(32767.0))
        out.append(Int16(q))
    return out^
