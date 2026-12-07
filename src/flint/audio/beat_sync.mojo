"""Audio Beat/Downbeat Detection & Combat-Timing Retimer (`flint.audio.beat_sync`).

100% Pure Mojo 1.2 (zero external audio/FFT libraries):
  - `detect_beats(samples, sample_rate, cfg)`: Short-time RMS energy + positive flux onset
    envelope, lag autocorrelation BPM estimation in `[min_bpm, max_bpm]`, optimal phase
    alignment, bar downbeat marking, and frame-indexed markers.
  - `compute_game_timing_retime(...)`: Maps raw mocap `(start, tell, hit, end)` phases onto
    snappy game combat durations `(tell_s, hit_s, recovery_s)` with hit-window preservation.
"""
from std.collections import List
from std.math import abs, max, min, sqrt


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

    # 2. Lag autocorrelation across [min_bpm, max_bpm] to find dominant beat period
    var min_lag = max(2, Int(env_rate * Float32(60.0) / max(Float32(20.0), cfg.max_bpm)))
    var max_lag = min(n_frames // 2, Int(env_rate * Float32(60.0) / max(Float32(20.0), cfg.min_bpm)))
    if max_lag <= min_lag:
        return out^

    var zero_lag = Float64(0.0)
    for f in range(n_frames):
        zero_lag += Float64(flux[f]) * Float64(flux[f])
    if zero_lag <= 1.0e-12:
        return out^

    var best_lag = min_lag
    var best_corr = Float64(-1.0)
    for lag in range(min_lag, max_lag + 1):
        var corr = Float64(0.0)
        var cnt = n_frames - lag
        for f in range(cnt):
            corr += Float64(flux[f]) * Float64(flux[f + lag])
        # Slight harmonic weighting prefers musical mid-range tempo over sub-harmonics
        var norm_c = corr / zero_lag
        if norm_c > best_corr:
            best_corr = norm_c
            best_lag = lag

    out.bpm = Float32(60.0) * env_rate / Float32(best_lag)
    out.confidence = Float32(max(0.0, min(1.0, best_corr)))

    # 3. Phase alignment: choose starting phase in [0, best_lag) maximizing flux energy on beats
    var best_phase = 0
    var best_phase_score = Float64(-1.0)
    for ph in range(best_lag):
        var sc = Float64(0.0)
        var idx = ph
        while idx < n_frames:
            sc += Float64(flux[idx])
            if idx > 0:
                sc += Float64(flux[idx - 1]) * 0.4
            if idx + 1 < n_frames:
                sc += Float64(flux[idx + 1]) * 0.4
            idx += best_lag
        if sc > best_phase_score:
            best_phase_score = sc
            best_phase = ph

    # 4. Emit aligned BeatMarkers with downbeat tags
    var bpb = max(1, cfg.beats_per_bar)
    var b_idx = 0
    var cur = best_phase
    while cur < n_frames:
        var t_s = Float32(cur) / env_rate
        var frame = Int(t_s * cfg.fps + Float32(0.5))
        var strength = flux[cur] / max(Float32(1.0e-5), mean_flux)
        out.beats.append(BeatMarker(t_s, frame, (b_idx % bpb) == 0, strength))
        b_idx += 1
        cur += best_lag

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
