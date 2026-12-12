"""Audio Beat/Downbeat Detection & Combat-Timing Retimer (`flint.audio.beat_sync`).

100% Pure Mojo 1.2 (zero external audio/FFT libraries):
  - `detect_beats(samples, sample_rate, cfg)`: Short-time RMS energy + positive flux onset
    envelope, lag autocorrelation BPM estimation in `[min_bpm, max_bpm]`, optimal phase
    alignment, bar downbeat marking, and frame-indexed markers.
  - `compute_game_timing_retime(...)`: Maps raw mocap `(start, tell, hit, end)` phases onto
    snappy game combat durations `(tell_s, hit_s, recovery_s)` with hit-window preservation.
"""
from std.collections import List
from std.math import abs, ceil, exp, floor, isfinite, log, max, min, sqrt


struct BeatDetectConfig(Copyable, ImplicitlyCopyable, Movable):
    var fps: Float32
    var min_bpm: Float32
    var max_bpm: Float32
    var sensitivity: Float32
    var beats_per_bar: Int
    var hop_samples: Int

    def __init__(
        out self,
        fps: Float32 = 30.0,
        min_bpm: Float32 = 70.0,
        max_bpm: Float32 = 180.0,
        sensitivity: Float32 = 1.35,
        beats_per_bar: Int = 4,
        hop_samples: Int = 512,
    ):
        self.fps = fps
        self.min_bpm = min_bpm
        self.max_bpm = max_bpm
        self.sensitivity = sensitivity
        self.beats_per_bar = beats_per_bar
        self.hop_samples = hop_samples


struct BeatMarker(Copyable, ImplicitlyCopyable, Movable):
    var time_s: Float32
    var frame: Int
    var is_downbeat: Bool
    var strength: Float32

    def __init__(
        out self,
        time_s: Float32 = 0.0,
        frame: Int = 0,
        is_downbeat: Bool = False,
        strength: Float32 = 0.0,
    ):
        self.time_s = time_s
        self.frame = frame
        self.is_downbeat = is_downbeat
        self.strength = strength


struct BeatTrack(Copyable, Movable):
    var bpm: Float32
    var confidence: Float32
    var duration_s: Float32
    var beats: List[BeatMarker]
    var onsets_s: List[Float32]

    def __init__(out self):
        self.bpm = 0.0
        self.confidence = 0.0
        self.duration_s = 0.0
        self.beats = List[BeatMarker]()
        self.onsets_s = List[Float32]()

    def to_json(self, compact: Bool = True) -> String:
        if compact:
            return (
                "{\"bpm\":"
                + String(self.bpm)
                + ",\"confidence\":"
                + String(self.confidence)
                + ",\"beats\":"
                + String(len(self.beats))
                + ",\"onsets\":"
                + String(len(self.onsets_s))
                + "}"
            )
        var s = (
            "{\"bpm\":"
            + String(self.bpm)
            + ",\"confidence\":"
            + String(self.confidence)
            + ",\"duration_s\":"
            + String(self.duration_s)
            + ",\"beat_frames\":["
        )
        for i in range(len(self.beats)):
            if i > 0:
                s += ","
            s += String(self.beats[i].frame)
        s += "]}"
        return s^


def detect_beats(
    samples: List[Float32], sample_rate: Int, cfg: BeatDetectConfig = BeatDetectConfig()
) -> BeatTrack:
    """Estimates BPM, beat grid, downbeats & strong onsets directly from mono PCM samples."""
    var out = BeatTrack()
    var n = len(samples)
    if n == 0 or sample_rate <= 0:
        return out^

    out.duration_s = Float32(n) / Float32(sample_rate)
    var hop = max(64, cfg.hop_samples)
    var win = hop * 2
    var n_frames = (n - win) // hop + 1
    if n_frames < 4:
        return out^

    var env_rate = Float32(sample_rate) / Float32(hop)

    # 1. Compute short-time RMS energy & positive energy-flux onset envelope
    var energy = List[Float32](capacity=n_frames)
    for f in range(n_frames):
        var start = f * hop
        var acc = Float32(0.0)
        for k in range(win):
            var s = samples[start + k]
            acc += s * s
        energy.append(sqrt(acc / Float32(win)))

    var flux = List[Float32](length=n_frames, fill=Float32(0.0))
    var mean_flux = Float32(0.0)
    for f in range(1, n_frames):
        var diff = energy[f] - energy[f - 1]
        if diff > Float32(0.0):
            flux[f] = diff
            mean_flux += diff
    mean_flux /= Float32(max(1, n_frames - 1))

    # Peak-pick salient onset timestamps
    var onset_thresh = max(Float32(1.0e-5), mean_flux * cfg.sensitivity)
    for f in range(1, n_frames - 1):
        if flux[f] > onset_thresh and flux[f] >= flux[f - 1] and flux[f] > flux[f + 1]:
            out.onsets_s.append(Float32(f) / env_rate)

    # 2. Lag autocorrelation across [min_bpm, max_bpm] with 2x / 0.5x harmonic octave weighting
    #    and parabolic peak interpolation for sub-hop BPM accuracy
    var min_lag = max(2, Int(env_rate * Float32(60.0) / max(Float32(20.0), cfg.max_bpm)))
    var max_lag = min(
        n_frames // 2,
        Int(env_rate * Float32(60.0) / max(Float32(20.0), cfg.min_bpm) + Float32(0.5)),
    )
    if max_lag <= min_lag:
        return out^

    var zero_lag = Float64(0.0)
    for f in range(n_frames):
        zero_lag += Float64(flux[f]) * Float64(flux[f])
    if zero_lag <= 1.0e-12:
        return out^

    var max_acf_lag = min(n_frames - 1, max(max_lag + 1, max_lag * 2 + 1))
    var acf = List[Float64](length=max_acf_lag + 1, fill=Float64(0.0))
    for lag in range(1, max_acf_lag + 1):
        var corr = Float64(0.0)
        var cnt = n_frames - lag
        for f in range(cnt):
            corr += Float64(flux[f]) * Float64(flux[f + lag])
        acf[lag] = corr / zero_lag

    var best_lag = min_lag
    var best_score = Float64(-1.0)
    var inv_ln2 = Float64(1.4426950408889634)
    for lag in range(min_lag, max_lag + 1):
        # 3-tap local lobe strength removes half-hop scalloping loss when comparing octave candidates
        var c1 = acf[lag]
        if lag > 1:
            c1 += Float64(0.5) * acf[lag - 1]
        if lag + 1 <= max_acf_lag:
            c1 += Float64(0.5) * acf[lag + 1]

        var lag_2x = lag * 2
        var c_2x = Float64(0.0)
        if lag_2x <= max_acf_lag:
            for d2 in range(-1, 2):
                var k2 = lag_2x + d2
                if k2 >= 1 and k2 <= max_acf_lag:
                    var l2_val = acf[k2]
                    if k2 > 1:
                        l2_val += Float64(0.5) * acf[k2 - 1]
                    if k2 + 1 <= max_acf_lag:
                        l2_val += Float64(0.5) * acf[k2 + 1]
                    if l2_val > c_2x:
                        c_2x = l2_val

        var lag_h0 = lag // 2
        var lag_h1 = (lag + 1) // 2
        var c_half = Float64(0.0)
        if lag_h0 >= 1 and lag_h1 <= max_acf_lag:
            var lh0 = acf[lag_h0]
            if lag_h0 > 1:
                lh0 += Float64(0.5) * acf[lag_h0 - 1]
            if lag_h0 + 1 <= max_acf_lag:
                lh0 += Float64(0.5) * acf[lag_h0 + 1]
            var lh1 = acf[lag_h1]
            if lag_h1 > 1:
                lh1 += Float64(0.5) * acf[lag_h1 - 1]
            if lag_h1 + 1 <= max_acf_lag:
                lh1 += Float64(0.5) * acf[lag_h1 + 1]
            c_half = Float64(0.5) * (lh0 + lh1)

        # Genuine harmonic (2x / 0.5x octave) weighting + gentle mid-tempo prior (~120 BPM)
        var bpm_cand = Float64(60.0) * Float64(env_rate) / Float64(lag)
        var log_oct = log(max(Float64(1.0), bpm_cand) / Float64(120.0)) * inv_ln2
        var tempo_prior = Float64(0.80) + Float64(0.20) * exp(
            Float64(-0.5) * (log_oct / Float64(0.85)) * (log_oct / Float64(0.85))
        )
        var score = (Float64(0.65) * c1 + Float64(0.28) * c_2x + Float64(0.07) * c_half) * tempo_prior
        if score > best_score:
            best_score = score
            best_lag = lag

    # Re-center on local raw ACF peak if octave weighting chose a 1-hop shoulder, then
    # apply parabolic peak interpolation so BPM is not quantized to integer hop lags
    var peak_lag = best_lag
    if peak_lag > min_lag and acf[peak_lag - 1] > acf[peak_lag]:
        var right_c = acf[peak_lag + 1] if peak_lag + 1 <= max_acf_lag else Float64(-1.0)
        if acf[peak_lag - 1] >= right_c:
            peak_lag -= 1
    elif peak_lag < max_lag and peak_lag + 1 <= max_acf_lag and acf[peak_lag + 1] > acf[peak_lag]:
        peak_lag += 1

    var refined_lag = Float64(peak_lag)
    var best_corr = acf[peak_lag]
    if peak_lag > 1 and peak_lag + 1 <= max_acf_lag:
        var y_m = acf[peak_lag - 1]
        var y_0 = acf[peak_lag]
        var y_p = acf[peak_lag + 1]
        var denom = y_m - Float64(2.0) * y_0 + y_p
        if y_0 >= y_m and y_0 >= y_p and denom < Float64(-1.0e-12):
            var delta = Float64(0.5) * (y_m - y_p) / denom
            delta = max(Float64(-0.5), min(Float64(0.5), delta))
            refined_lag = Float64(peak_lag) + delta
            var interp_corr = y_0 - Float64(0.25) * (y_m - y_p) * delta
            if interp_corr > best_corr:
                best_corr = interp_corr

    # Cross-check with parabolic peak at 2x harmonic lag (doubles period resolution when strong)
    var lag2_center = Int(refined_lag * Float64(2.0) + Float64(0.5))
    if lag2_center >= 2 and lag2_center + 1 <= max_acf_lag:
        var l2 = lag2_center
        if acf[lag2_center - 1] > acf[l2]:
            l2 = lag2_center - 1
        if acf[lag2_center + 1] > acf[l2]:
            l2 = lag2_center + 1
        if l2 > 1 and l2 + 1 <= max_acf_lag and acf[l2] > best_corr * Float64(0.5):
            var y2_m = acf[l2 - 1]
            var y2_0 = acf[l2]
            var y2_p = acf[l2 + 1]
            var d2 = y2_m - Float64(2.0) * y2_0 + y2_p
            if y2_0 >= y2_m and y2_0 >= y2_p and d2 < Float64(-1.0e-12):
                var delta2 = max(Float64(-0.5), min(Float64(0.5), Float64(0.5) * (y2_m - y2_p) / d2))
                var half_lag2 = (Float64(l2) + delta2) * Float64(0.5)
                if abs(half_lag2 - refined_lag) < Float64(0.75):
                    refined_lag = Float64(0.5) * (refined_lag + half_lag2)

    var est_bpm = Float64(60.0) * Float64(env_rate) / max(Float64(1.0), refined_lag)
    out.bpm = Float32(max(Float64(cfg.min_bpm), min(Float64(cfg.max_bpm), est_bpm)))
    out.confidence = Float32(max(Float64(0.0), min(Float64(1.0), best_corr)))

    # 3. Phase alignment: choose starting phase in [0, peak_lag) maximizing flux energy on beats
    var phase_range = max(1, peak_lag)
    var best_phase = 0
    var best_phase_score = Float64(-1.0)
    for ph in range(phase_range):
        var sc = Float64(0.0)
        var step = 0
        while True:
            var idx = Int(Float64(ph) + Float64(step) * refined_lag + Float64(0.5))
            if idx >= n_frames:
                break
            sc += Float64(flux[idx])
            if idx > 0:
                sc += Float64(flux[idx - 1]) * 0.4
            if idx + 1 < n_frames:
                sc += Float64(flux[idx + 1]) * 0.4
            step += 1
        if sc > best_phase_score:
            best_phase_score = sc
            best_phase = ph

    # 4. Emit aligned BeatMarkers with downbeat tags along continuous refined_lag period
    var bpb = max(1, cfg.beats_per_bar)
    var b_idx = 0
    while True:
        var cur_f = Float64(best_phase) + Float64(b_idx) * refined_lag
        var cur = Int(cur_f + Float64(0.5))
        if cur >= n_frames:
            break
        var t_s = Float32(cur_f / Float64(env_rate))
        var frame = Int(t_s * cfg.fps + Float32(0.5))
        var strength = flux[cur] / max(Float32(1.0e-5), mean_flux)
        out.beats.append(BeatMarker(t_s, frame, (b_idx % bpb) == 0, strength))
        b_idx += 1

    return out^


# ---------------------------------------------------------------------------
# Game Combat-Timing Retimer (`tell_s`, `hit_s`, `recovery_s`)
# ---------------------------------------------------------------------------


struct RetimeKey(Copyable, ImplicitlyCopyable, Movable):
    var out_time_s: Float32
    var source_time_s: Float32
    var out_frame: Int

    def __init__(out self, out_time_s: Float32 = 0.0, source_time_s: Float32 = 0.0, out_frame: Int = 0):
        self.out_time_s = out_time_s
        self.source_time_s = source_time_s
        self.out_frame = out_frame


struct RetimeCurve(Copyable, Movable):
    var keys: List[RetimeKey]
    var total_duration_s: Float32
    var fps: Float32

    def __init__(out self, fps: Float32 = 30.0):
        self.keys = List[RetimeKey]()
        self.total_duration_s = 0.0
        self.fps = fps

    def eval_source_time(self, out_t: Float32) -> Float32:
        """Evaluates mapped source mocap timestamp for any playback time `out_t`."""
        var n = len(self.keys)
        if n == 0:
            return out_t
        if out_t <= self.keys[0].out_time_s:
            return self.keys[0].source_time_s
        if out_t >= self.keys[n - 1].out_time_s:
            return self.keys[n - 1].source_time_s
        for i in range(n - 1):
            var k0 = self.keys[i]
            var k1 = self.keys[i + 1]
            if out_t >= k0.out_time_s and out_t <= k1.out_time_s:
                var span = max(Float32(1.0e-6), k1.out_time_s - k0.out_time_s)
                var u = (out_t - k0.out_time_s) / span
                return k0.source_time_s + (k1.source_time_s - k0.source_time_s) * u
        return self.keys[n - 1].source_time_s

    def to_json(self) -> String:
        var s = "{\"fps\":" + String(self.fps) + ",\"duration_s\":" + String(self.total_duration_s) + ",\"keys\":["
        for i in range(len(self.keys)):
            if i > 0:
                s += ","
            var k = self.keys[i]
            s += (
                "{\"out_s\":"
                + String(k.out_time_s)
                + ",\"src_s\":"
                + String(k.source_time_s)
                + ",\"frame\":"
                + String(k.out_frame)
                + "}"
            )
        s += "]}"
        return s^


def compute_game_timing_retime(
    source_start: Float32,
    source_tell: Float32,
    source_hit: Float32,
    source_end: Float32,
    tell_s: Float32,
    hit_s: Float32,
    recovery_s: Float32,
    fps: Float32 = 30.0,
) -> RetimeCurve:
    """Builds a 4-key game-feel combat retime curve mapping raw mocap action timings onto
    crisp `(tell_s, hit_s, recovery_s)` gameplay windows (mirrors FormFrame's `game-timing`)."""
    var c = RetimeCurve(fps)
    var t0 = Float32(0.0)
    var t1 = max(Float32(0.01), tell_s)
    var t2 = t1 + max(Float32(0.01), hit_s)
    var t3 = t2 + max(Float32(0.01), recovery_s)
    c.total_duration_s = t3

    c.keys.append(RetimeKey(t0, source_start, Int(t0 * fps + Float32(0.5))))
    c.keys.append(RetimeKey(t1, source_tell, Int(t1 * fps + Float32(0.5))))
    c.keys.append(RetimeKey(t2, source_hit, Int(t2 * fps + Float32(0.5))))
    c.keys.append(RetimeKey(t3, source_end, Int(t3 * fps + Float32(0.5))))
    return c^


def snap_hit_to_nearest_beat(track: BeatTrack, desired_hit_s: Float32) -> Float32:
    """Snaps a combat/cutscene hit timestamp to the nearest detected musical beat."""
    if len(track.beats) == 0:
        return desired_hit_s
    var best_t = track.beats[0].time_s
    var best_d = abs(best_t - desired_hit_s)
    for i in range(1, len(track.beats)):
        var d = abs(track.beats[i].time_s - desired_hit_s)
        if d < best_d:
            best_d = d
            best_t = track.beats[i].time_s
    return best_t


# ---------------------------------------------------------------------------
# Live Sample-Accurate Musical Beat Clock (Synced to RT `AudioClock`)
# ---------------------------------------------------------------------------


@fieldwise_init
struct BeatWindowState(Copyable, ImplicitlyCopyable, Movable):
    """Real-time musical beat/bar phase evaluated directly from `AudioServer`'s RT sample clock."""
    var sample_frame: Int64
    var continuous_beat: Float64
    var beat_index: Int
    var bar_index: Int
    var beat_in_bar: Float32
    var beat_phase: Float32       # [0, 1) within current beat
    var distance_to_beat: Float32 # [0, 0.5] distance in beats to nearest beat boundary
    var is_downbeat: Bool
    var samples_to_next_beat: Int64

    def __init__(out self):
        self.sample_frame = 0
        self.continuous_beat = 0.0
        self.beat_index = 0
        self.bar_index = 0
        self.beat_in_bar = 0.0
        self.beat_phase = 0.0
        self.distance_to_beat = 0.0
        self.is_downbeat = True
        self.samples_to_next_beat = 0

    def in_hit_window(self, tolerance_beats: Float32 = 0.12) -> Bool:
        return self.distance_to_beat <= max(Float32(0.0), tolerance_beats)


struct LiveBeatClock(Copyable, ImplicitlyCopyable, Movable):
    """Sample-accurate musical timeline binding `AudioClock`, `MusicDirector`, `Cycles`, and combat `beat_sync`."""
    var sample_rate: Int
    var bpm: Float32
    var beats_per_bar: Int
    var origin_sample_frame: Int64

    def __init__(
        out self,
        sample_rate: Int = 48000,
        bpm: Float32 = 120.0,
        beats_per_bar: Int = 4,
        origin_sample_frame: Int64 = 0,
    ):
        self.sample_rate = max(8000, sample_rate)
        self.bpm = max(Float32(20.0), min(Float32(320.0), bpm if isfinite(bpm) else Float32(120.0)))
        self.beats_per_bar = max(1, beats_per_bar)
        self.origin_sample_frame = max(Int64(0), origin_sample_frame)

    def samples_per_beat(self) -> Float64:
        return Float64(self.sample_rate) * 60.0 / Float64(max(Float32(1.0), self.bpm))

    def beat_to_sample_frame(self, beat: Float64) -> Int64:
        var offset = Int64(floor(max(0.0, beat) * self.samples_per_beat() + 0.5))
        return self.origin_sample_frame + offset

    def sample_frame_to_beat(self, rt_sample_frame: Int64) -> Float64:
        var rel = max(Int64(0), rt_sample_frame - self.origin_sample_frame)
        return Float64(rel) / self.samples_per_beat()

    def next_quantized_sample_frame(self, rt_sample_frame: Int64, quantize_beats: Float32 = 1.0) -> Int64:
        var cur_b = self.sample_frame_to_beat(rt_sample_frame)
        var q = Float64(quantize_beats)
        if not isfinite(quantize_beats) or q <= 0.0:
            return max(self.origin_sample_frame, rt_sample_frame)
        var target_b = ceil((cur_b + 1.0e-6) / q) * q
        return self.beat_to_sample_frame(max(cur_b, target_b))

    def evaluate_at_sample(self, rt_sample_frame: Int64) -> BeatWindowState:
        var st = BeatWindowState()
        st.sample_frame = rt_sample_frame
        var b = self.sample_frame_to_beat(rt_sample_frame)
        st.continuous_beat = b
        var b_floor = floor(b)
        var bi = Int(b_floor)
        st.beat_index = bi
        st.bar_index = bi // self.beats_per_bar
        st.beat_in_bar = Float32(b - Float64(st.bar_index * self.beats_per_bar))
        var ph = Float32(b - b_floor)
        st.beat_phase = ph
        st.distance_to_beat = min(ph, Float32(1.0) - ph)
        st.is_downbeat = (bi % self.beats_per_bar) == 0 and st.distance_to_beat <= Float32(0.15)
        var next_sf = self.beat_to_sample_frame(b_floor + 1.0)
        st.samples_to_next_beat = max(Int64(0), next_sf - rt_sample_frame)
        return st
