"""Zero-WAV Procedural Biome, Weather & Vehicle Soundscape Synthesizer (`flint.audio.biome_soundscape`).

Synthesizes continuous environmental and vehicle audio directly from procedural world,
weather, and physics state without static looping WAV assets:
  - `BiomeWeatherState` & `BiomeSoundscapeGenerator`: fuses `flint.platform.dsp.GranularBiomeSynth`,
    Aeolian wind bandpass `CytomicSVF`, foliage rustle high-pass/bandpass `PinkNoise`,
    stochastic raindrop strikes into `flint.audio.foley.ModalFoleyBank` (surface-material aware),
    and direct 4-channel `FoaBus` spatialization (`flint.audio.ambisonics`).
  - `VehicleSoundscapeGenerator`: wires `flint.platform.dsp.VehicleHarmonicSynth` + tire-slip
    screech/scrub + road-rumble + suspension jolt synthesis directly to `flint.physics.vehicle.VehicleChassis`.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from flint.core.math import Vec3
from flint.core.rng import DetRng
from flint.platform.dsp import (
    CytomicSVF,
    DSP_TAU,
    GranularBiomeSynth,
    PinkNoise,
    VehicleHarmonicSynth,
    equal_power_gains,
    soft_clip_tanh,
)
from flint.physics.vehicle import VehicleChassis
from flint.audio.foley import (
    FOLEY_MAT_FOLIAGE,
    FOLEY_MAT_STEEL,
    FOLEY_MAT_STONE,
    FOLEY_MAT_WATER,
    ModalFoleyBank,
)
from flint.audio.ambisonics import FoaBus, foa_encode_dir


@always_inline
def _clamp_fin(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@fieldwise_init
struct BiomeWeatherState(Copyable, ImplicitlyCopyable, Movable):
    """Real-time environmental inputs driving zero-WAV biome soundscape synthesis."""
    var wind_speed_mps: Float32
    var wind_dir: Vec3
    var gustiness: Float32
    var rain_intensity: Float32
    var foliage_density: Float32
    var wetness: Float32
    var surface_material_id: Int
    var time_of_day_01: Float32

    def __init__(out self):
        self.wind_speed_mps = 4.5
        self.wind_dir = Vec3(1.0, 0.0, 0.0)
        self.gustiness = 0.35
        self.rain_intensity = 0.0
        self.foliage_density = 0.65
        self.wetness = 0.15
        self.surface_material_id = FOLEY_MAT_STONE
        self.time_of_day_01 = 0.5


def blend_biome_weather(a: BiomeWeatherState, b: BiomeWeatherState, t_in: Float32) -> BiomeWeatherState:
    """Blends two biome weather zones smoothly for multi-zone environmental soundscape transitions."""
    var t = _clamp_fin(t_in, 0.0, 1.0, 0.0)
    var inv = Float32(1.0) - t
    var out = BiomeWeatherState()
    out.wind_speed_mps = a.wind_speed_mps * inv + b.wind_speed_mps * t
    out.wind_dir = (a.wind_dir * inv + b.wind_dir * t).normalized()
    out.gustiness = a.gustiness * inv + b.gustiness * t
    out.rain_intensity = a.rain_intensity * inv + b.rain_intensity * t
    out.foliage_density = a.foliage_density * inv + b.foliage_density * t
    out.wetness = a.wetness * inv + b.wetness * t
    out.surface_material_id = a.surface_material_id if t < Float32(0.5) else b.surface_material_id
    out.time_of_day_01 = a.time_of_day_01 * inv + b.time_of_day_01 * t
    return out


struct BiomeSoundscapeGenerator(Movable):
    """Zero-WAV procedural wind, rain, foliage-rustle, and puddle-splash generator.
    Updates `CytomicSVF` coefficients at a 32-sample control sub-block rate (zero 48 kHz `tan()`)."""
    var sample_rate: Float32
    var granular: GranularBiomeSynth
    var wind_svf: CytomicSVF
    var rustle_svf: CytomicSVF
    var rain_svf: CytomicSVF
    var pink_wind: PinkNoise
    var pink_rustle: PinkNoise
    var foley: ModalFoleyBank
    var rng: DetRng
    var gust_phase: Float32
    var drop_accum: Float32
    var ctrl_interval: Int
    var ctrl_counter: Int
    var cur_gust_mod: Float32
    var gust_mod_step: Float32
    var svf_update_count: Int
    var circadian_phase: Float32
    var cricket_carrier_phase: Float32
    var cricket_pulse_phase: Float32

    def __init__(out self, sample_rate: Float32 = 48000.0, seed: UInt64 = 0xB10E50AD):
        var sr = _clamp_fin(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.granular = GranularBiomeSynth(sr)
        self.wind_svf = CytomicSVF(280.0, 1.8, sr)
        self.rustle_svf = CytomicSVF(2200.0, 1.1, sr)
        self.rain_svf = CytomicSVF(3800.0, 0.9, sr)
        self.pink_wind = PinkNoise()
        self.pink_rustle = PinkNoise()
        self.foley = ModalFoleyBank(sr, seed)
        self.rng = DetRng(seed if seed != UInt64(0) else UInt64(1))
        self.gust_phase = 0.0
        self.drop_accum = 0.0
        self.ctrl_interval = 32
        self.ctrl_counter = 0
        self.cur_gust_mod = 1.0
        self.gust_mod_step = 0.0
        self.svf_update_count = 0
        self.circadian_phase = 0.0
        self.cricket_carrier_phase = 0.0
        self.cricket_pulse_phase = 0.0

    def _update_control_rate(mut self, wind_spd: Float32, gust: Float32):
        """Control-rate (every 32 samples) SVF & gust LFO coefficient update — zero per-sample `tan()`/`sin()`."""
        var next_phase = self.gust_phase + (Float32(0.18 + 0.35 * gust) * Float32(self.ctrl_interval)) / self.sample_rate
        if next_phase >= Float32(1.0):
            next_phase -= Float32(1.0)
        var g0 = Float32(1.0) + gust * Float32(0.45) * sin(DSP_TAU * self.gust_phase)
        var g1 = Float32(1.0) + gust * Float32(0.45) * sin(DSP_TAU * next_phase)
        self.cur_gust_mod = g0
        self.gust_mod_step = (g1 - g0) * (Float32(1.0) / Float32(max(1, self.ctrl_interval)))
        self.gust_phase = next_phase

        var eff_wind = wind_spd * g0
        var wind_norm = min(Float32(1.0), eff_wind / Float32(25.0))
        var wind_fc = Float32(140.0) + wind_norm * Float32(620.0)
        var rustle_fc = Float32(1400.0) + wind_norm * Float32(2800.0)
        self.wind_svf.set_params(wind_fc, Float32(1.6) + gust * Float32(1.4), self.sample_rate)
        self.rustle_svf.set_params(rustle_fc, Float32(0.95), self.sample_rate)
        self.svf_update_count += 1

    def _step_components(mut self, weather: BiomeWeatherState) -> Tuple[Float32, Float32, Float32]:
        """Returns `(wind_sample, foliage_sample, rain_sample)` for one audio frame (zero per-sample `tan()`)."""
        var wind_spd = _clamp_fin(weather.wind_speed_mps, 0.0, 40.0, 0.0)
        var gust = _clamp_fin(weather.gustiness, 0.0, 1.0, 0.0)
        var rain = _clamp_fin(weather.rain_intensity, 0.0, 1.0, 0.0)
        var foliage = _clamp_fin(weather.foliage_density, 0.0, 1.0, 0.0)
        var wet = _clamp_fin(weather.wetness, 0.0, 1.0, 0.0)
        var tod = _clamp_fin(weather.time_of_day_01, 0.0, 1.0, 0.5)
        # Circadian weighting: daylight peaks at noon (0.5), night peaks at midnight (0.0/1.0)
        var day_weight = max(Float32(0.0), Float32(0.5) - Float32(0.5) * cos(DSP_TAU * tod))
        var night_weight = Float32(1.0) - day_weight
        # Dawn chorus peaks around tod=0.25..0.33
        var dawn_dist = abs(tod - Float32(0.28))
        var dawn_weight = max(Float32(0.0), Float32(1.0) - dawn_dist * Float32(7.0))

        # Control-rate SVF & gust update every 32 samples (1.5 kHz @ 48 kHz)
        if self.ctrl_counter <= 0:
            self._update_control_rate(wind_spd, gust)
            self.ctrl_counter = self.ctrl_interval
        self.ctrl_counter -= 1
        var gust_mod = self.cur_gust_mod
        self.cur_gust_mod += self.gust_mod_step
        var eff_wind = wind_spd * gust_mod
        var wind_norm = min(Float32(1.0), eff_wind / Float32(25.0))

        # 1. Aeolian wind (slightly warmer/calmer at night, brighter thermal gusts by day)
        var w_noise = self.pink_wind.next()
        var w_bp = self.wind_svf.process(w_noise)
        var gran = self.granular.step(wind_norm * Float32(1.2) + rain * Float32(0.5))
        var tod_wind_scale = Float32(0.85) + day_weight * Float32(0.25)
        var wind_s = soft_clip_tanh((w_bp * Float32(0.65) + gran * Float32(0.35)) * (Float32(0.08) + wind_norm * Float32(0.75)) * tod_wind_scale)

        # 2. Foliage rustle + time-of-day bio-ambience (nocturnal crickets at night, dawn harmonic warble)
        var r_raw = self.pink_rustle.next()
        var r_filt = self.rustle_svf.process(r_raw)
        var rustle_gain = foliage * (Float32(0.04) + wind_norm * Float32(0.65) + rain * Float32(0.25))
        var bio_s = Float32(0.0)
        var dry_calm = max(Float32(0.0), Float32(1.0) - rain * Float32(0.85)) * (Float32(0.25) + foliage * Float32(0.75))
        if dry_calm > Float32(0.02):
            self.cricket_pulse_phase += Float32(3.8) / self.sample_rate
            if self.cricket_pulse_phase >= Float32(1.0):
                self.cricket_pulse_phase -= Float32(1.0)
            self.circadian_phase += Float32(0.55) / self.sample_rate
            if self.circadian_phase >= Float32(1.0):
                self.circadian_phase -= Float32(1.0)
            var chirp_hz = Float32(4350.0) if night_weight > Float32(0.5) else (Float32(2650.0) + sin(DSP_TAU * self.circadian_phase) * Float32(420.0))
            self.cricket_carrier_phase += chirp_hz / self.sample_rate
            if self.cricket_carrier_phase >= Float32(1.0):
                self.cricket_carrier_phase -= Float32(1.0)
            var carrier = sin(DSP_TAU * self.cricket_carrier_phase)
            if night_weight > Float32(0.35):
                var gate_n = max(Float32(0.0), sin(DSP_TAU * self.cricket_pulse_phase))
                var burst_n = max(Float32(0.0), sin(DSP_TAU * self.circadian_phase))
                bio_s += carrier * gate_n * gate_n * burst_n * (night_weight - Float32(0.35)) * dry_calm * Float32(0.14)
            if dawn_weight > Float32(0.01):
                var gate_d = max(Float32(0.0), sin(DSP_TAU * self.cricket_pulse_phase * Float32(0.5)))
                bio_s += carrier * gate_d * dawn_weight * dry_calm * Float32(0.10)
        var foliage_s = soft_clip_tanh(r_filt * rustle_gain + bio_s)

        # 3. Stochastic raindrop foley strikes + continuous rain sheet
        var rain_s = Float32(0.0)
        if rain > Float32(1.0e-4):
            var drops_per_sec = Float32(4.0) + rain * Float32(42.0)
            self.drop_accum += drops_per_sec / self.sample_rate
            if self.drop_accum >= Float32(1.0):
                self.drop_accum -= Float32(1.0)
                var pick = self.rng.next_f32()
                var mat = weather.surface_material_id
                if wet > Float32(0.45) and pick < wet * Float32(0.6):
                    mat = FOLEY_MAT_WATER
                elif foliage > Float32(0.35) and pick > Float32(0.65):
                    mat = FOLEY_MAT_FOLIAGE
                var pan = self.rng.next_f32() * Float32(1.6) - Float32(0.8)
                var imp = Float32(0.35) + rain * Float32(1.1) * (Float32(0.5) + self.rng.next_f32() * Float32(0.5))
                if mat == FOLEY_MAT_WATER:
                    _ = self.foley.trigger_splash(imp, Float32(1.5) + rain * Float32(2.5), Float32(0.08), pan)
                else:
                    _ = self.foley.trigger_impact(mat, imp, Float32(1.5) + rain * Float32(2.0), Float32(0.15), pan)
            var sheet = self.rain_svf.process(self.rng.next_f32() * Float32(2.0) - Float32(1.0)) * (rain * Float32(0.22))
            rain_s = sheet

        var foley_lr = self.foley.render_sample()
        rain_s = soft_clip_tanh(rain_s + (foley_lr[0] + foley_lr[1]) * Float32(0.35))
        return (wind_s, foliage_s, rain_s)

    def render_stereo(mut self, weather: BiomeWeatherState, mut out_lr: List[Float32], frames: Int, additive: Bool = False):
        """Renders `frames` interleaved stereo samples of procedural biome weather."""
        var n = max(0, frames)
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, Float32(0.0))
        var wd = weather.wind_dir
        var pan = _clamp_fin(wd.x, -1.0, 1.0, 0.0) * Float32(0.45)
        var gp = equal_power_gains(pan)
        for i in range(n):
            var comp = self._step_components(weather)
            var l = soft_clip_tanh(comp[0] * gp[0] + comp[1] * Float32(0.75) + comp[2] * Float32(0.85))
            var r = soft_clip_tanh(comp[0] * gp[1] + comp[1] * Float32(0.70) + comp[2] * Float32(0.85))
            l = l if isfinite(l) else Float32(0.0)
            r = r if isfinite(r) else Float32(0.0)
            if additive:
                out_lr[i * 2 + 0] += l
                out_lr[i * 2 + 1] += r
            else:
                out_lr[i * 2 + 0] = l
                out_lr[i * 2 + 1] = r

    def render_foa(mut self, weather: BiomeWeatherState, mut bus: FoaBus):
        """Encodes wind (along `wind_dir`), overhead rain (`+Y`), and diffuse foliage into 4-ch FOA."""
        self.render_foa_frames(weather, bus, bus.frames, Float32(1.0))

    def render_foa_frames(mut self, weather: BiomeWeatherState, mut bus: FoaBus, frames: Int, gain: Float32 = 1.0):
        """RT-safe zero-alloc FOA biome weather synthesis for `frames <= bus.frames`."""
        var n = min(bus.frames, max(0, frames))
        var g = _clamp_fin(gain, 0.0, 4.0, 1.0)
        var g_wind = foa_encode_dir(weather.wind_dir) * g
        var g_rain = foa_encode_dir(Vec3(0.0, 1.0, 0.0)) * g
        var g_fol = (foa_encode_dir(Vec3(-1.0, 0.25, 0.0)) + foa_encode_dir(Vec3(1.0, 0.25, 0.0))) * (g * Float32(0.5))
        for i in range(n):
            var comp = self._step_components(weather)
            var frame = g_wind * comp[0] + g_rain * comp[2] + g_fol * comp[1]
            bus.add_frame(i, frame)


# ---------------------------------------------------------------------------
# Physics-Coupled Vehicle Powertrain & Tire-Slip Soundscape
# ---------------------------------------------------------------------------


@fieldwise_init
struct VehicleAudioTelemetry(Copyable, ImplicitlyCopyable, Movable):
    """Snapshot extracted directly from `VehicleChassis` driving powertrain & tire synthesis."""
    var engine_rpm: Float32
    var throttle_load: Float32
    var vehicle_speed_mps: Float32
    var max_tire_slip: Float32
    var suspension_jolt: Float32
    var grounded_wheels: Int


def extract_vehicle_audio_telemetry(chassis: VehicleChassis) -> VehicleAudioTelemetry:
    """Extracts RPM, load, speed, peak tire slip, and suspension jolt from `VehicleChassis`."""
    var rpm = _clamp_fin(chassis.engine_rpm, 650.0, 9500.0, 850.0)
    var load = _clamp_fin(chassis.throttle_input, 0.0, 1.5, 0.0)
    var spd = _clamp_fin(chassis.linear_vel.length(), 0.0, 140.0, 0.0)
    var max_slip = Float32(0.0)
    var max_jolt = Float32(0.0)
    var grounded = 0
    for i in range(len(chassis.wheel_states)):
        ref ws = chassis.wheel_states[i]
        if ws.grounded:
            grounded += 1
            var sr = abs(_clamp_fin(ws.slip_ratio, -2.0, 2.0, 0.0))
            var sa = abs(_clamp_fin(ws.slip_angle, -1.5, 1.5, 0.0))
            var slip = max(sr, sa * Float32(0.85))
            if slip > max_slip:
                max_slip = slip
            var cr = abs(_clamp_fin(ws.compression_rate, -20.0, 20.0, 0.0))
            if cr > max_jolt:
                max_jolt = cr
    return VehicleAudioTelemetry(rpm, load, spd, max_slip, max_jolt, grounded)


struct VehicleSoundscapeGenerator(Movable):
    """Zero-WAV vehicle engine, tire-slip screech, and road-rumble synth coupled to `VehicleChassis`.
    Updates screech SVF and oscillator recurrence at a 32-sample control rate (zero per-sample `tan()`/`sin()`)."""
    var sample_rate: Float32
    var engine: VehicleHarmonicSynth
    var screech_svf: CytomicSVF
    var rumble_svf: CytomicSVF
    var pink: PinkNoise
    var screech_phase: Float32
    var ctrl_interval: Int
    var ctrl_counter: Int
    var osc_re: Float32
    var osc_im: Float32
    var osc_cos: Float32
    var osc_sin: Float32
    var last_screech_hz: Float32
    var svf_update_count: Int

    def __init__(out self, sample_rate: Float32 = 48000.0):
        var sr = _clamp_fin(sample_rate, 8000.0, 192000.0, 48000.0)
        self.sample_rate = sr
        self.engine = VehicleHarmonicSynth(sr)
        self.screech_svf = CytomicSVF(1650.0, 4.5, sr)
        self.rumble_svf = CytomicSVF(110.0, 0.9, sr)
        self.pink = PinkNoise()
        self.screech_phase = 0.0
        self.ctrl_interval = 32
        self.ctrl_counter = 0
        self.osc_re = 1.0
        self.osc_im = 0.0
        var w = DSP_TAU * Float32(1650.0) / sr
        self.osc_cos = cos(w)
        self.osc_sin = sin(w)
        self.last_screech_hz = 1650.0
        self.svf_update_count = 0

    def step_telemetry(mut self, tel: VehicleAudioTelemetry) -> Float32:
        var eng = self.engine.step(tel.engine_rpm, tel.throttle_load) * Float32(0.55)

        # Tire-slip scrub & screech resonance when slip > 0.12 and wheel grounded
        var tire_s = Float32(0.0)
        var speed_gate = min(Float32(1.0), tel.vehicle_speed_mps / Float32(4.0))
        if tel.grounded_wheels > 0:
            var p = self.pink.next()
            var rumble = self.rumble_svf.process(p) * (min(Float32(1.0), tel.vehicle_speed_mps / Float32(35.0)) * Float32(0.28))
            var slip_excess = max(Float32(0.0), tel.max_tire_slip - Float32(0.12))
            if slip_excess > Float32(0.0) and speed_gate > Float32(0.05):
                if self.ctrl_counter <= 0:
                    var screech_hz = Float32(1150.0) + min(Float32(1.0), slip_excess) * Float32(950.0)
                    if abs(screech_hz - self.last_screech_hz) > Float32(2.0) or self.svf_update_count == 0:
                        self.screech_svf.set_params(screech_hz, Float32(4.8), self.sample_rate)
                        var w = DSP_TAU * screech_hz / self.sample_rate
                        self.osc_cos = cos(w)
                        self.osc_sin = sin(w)
                        self.last_screech_hz = screech_hz
                        self.svf_update_count += 1
                    # Renormalize quadrature oscillator once per 32 samples to prevent drift
                    var r2 = self.osc_re * self.osc_re + self.osc_im * self.osc_im
                    if r2 > Float32(1.0e-6):
                        var inv_r = Float32(1.0) / sqrt(r2)
                        self.osc_re *= inv_r
                        self.osc_im *= inv_r
                    else:
                        self.osc_re = 1.0
                        self.osc_im = 0.0
                    self.ctrl_counter = self.ctrl_interval
                self.ctrl_counter -= 1
                var next_re = self.osc_re * self.osc_cos - self.osc_im * self.osc_sin
                var next_im = self.osc_re * self.osc_sin + self.osc_im * self.osc_cos
                self.osc_re = next_re
                self.osc_im = next_im
                var squeal_osc = self.osc_im * Float32(0.35)
                var scrub = self.screech_svf.process(p + squeal_osc)
                tire_s = scrub * min(Float32(0.85), slip_excess * Float32(1.4)) * speed_gate
            var jolt = min(Float32(0.4), tel.suspension_jolt * Float32(0.08)) * rumble
            tire_s += rumble + jolt

        var mixed = soft_clip_tanh(eng + tire_s)
        return mixed if isfinite(mixed) else Float32(0.0)

    def step_from_chassis(mut self, chassis: VehicleChassis) -> Float32:
        return self.step_telemetry(extract_vehicle_audio_telemetry(chassis))

    def render_from_chassis(
        mut self,
        chassis: VehicleChassis,
        mut out_lr: List[Float32],
        frames: Int,
        pan: Float32 = 0.0,
        additive: Bool = False,
    ):
        var n = max(0, frames)
        if len(out_lr) < n * 2:
            out_lr.resize(n * 2, Float32(0.0))
        var tel = extract_vehicle_audio_telemetry(chassis)
        var gp = equal_power_gains(_clamp_fin(pan, -1.0, 1.0, 0.0))
        for i in range(n):
            var s = self.step_telemetry(tel)
            if additive:
                out_lr[i * 2 + 0] += s * gp[0]
                out_lr[i * 2 + 1] += s * gp[1]
            else:
                out_lr[i * 2 + 0] = s * gp[0]
                out_lr[i * 2 + 1] = s * gp[1]
