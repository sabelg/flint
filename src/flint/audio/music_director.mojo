"""Beat-Quantized Recorded-Stem Interactive Music Director (`flint.audio.music_director`).

Provides AAA horizontal + vertical adaptive music middleware in 100% Pure Mojo on top of `AudioServer`:
  - Musical clock tracking `bpm`, `beats_per_bar`, continuous `current_beat`, `current_bar`, and `beat_in_bar`.
  - Vertical stem layering: each `MusicSection` owns recorded stems (`MusicStemTrack`) with
    `[min_intensity, max_intensity]` activation ramps; `set_intensity(v)` smoothly crossfades stems
    in real time on `BUS_MUSIC`.
  - Horizontal bar/beat-quantized section transitions: `request_section(name, quantize_beats, crossfade_beats)`
    waits for the next bar or beat boundary before starting the incoming section's stems and
    crossfading out the outgoing section cleanly.
  - Beat-quantized rhythmic stinger overlays: `queue_stinger(asset_id, quantize_beats, gain)` fires
    one-shot recorded stingers synced to the musical grid.
  - ECS integration via `MusicDirectorResource` + `MusicDirectorPlugin` (`STAGE_LAST`, `exclusive=False`).
"""
from std.collections import List
from std.math import abs, ceil, cos, floor, isfinite, max, min, sin

from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
)
from flint.audio.beat_sync import BeatWindowState, LiveBeatClock
from flint.audio.server import AudioServer, BUS_MUSIC, SoundHandle
from flint.core.jobs import JobPool
from flint.ecs.world import ParallelCommands, World, comp_hash64
from flint.platform.dsp import DSP_PI


@always_inline
def _md_clamp01(v: Float32) -> Float32:
    if not isfinite(v):
        return Float32(0.0)
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _md_pos(v: Float32, fallback: Float32) -> Float32:
    if not isfinite(v) or v <= Float32(0.0):
        return fallback
    return v


struct MusicStemTrack(Copyable, Movable):
    """Single looping recorded stem inside a `MusicSection`, driven by intensity."""
    var name: String
    var asset_id: Int
    var min_intensity: Float32
    var max_intensity: Float32
    var base_gain: Float32
    var current_gain: Float32
    var target_gain: Float32
    var handle: SoundHandle

    def __init__(
        out self,
        name: String = "",
        asset_id: Int = -1,
        min_intensity: Float32 = 0.0,
        max_intensity: Float32 = 1.0,
        base_gain: Float32 = 1.0,
    ):
        self.name = name
        self.asset_id = asset_id
        self.min_intensity = _md_clamp01(min_intensity)
        self.max_intensity = max(self.min_intensity, _md_clamp01(max_intensity))
        self.base_gain = max(Float32(0.0), base_gain) if isfinite(base_gain) else Float32(1.0)
        self.current_gain = Float32(0.0)
        self.target_gain = Float32(0.0)
        self.handle = SoundHandle()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.asset_id = copy.asset_id
        self.min_intensity = copy.min_intensity
        self.max_intensity = copy.max_intensity
        self.base_gain = copy.base_gain
        self.current_gain = copy.current_gain
        self.target_gain = copy.target_gain
        self.handle = copy.handle

    def evaluate_gain(self, intensity: Float32) -> Float32:
        """Maps normalized `intensity` (`0..1`) onto stem gain."""
        var x = _md_clamp01(intensity)
        var span = self.max_intensity - self.min_intensity
        if span <= Float32(1.0e-5):
            if x >= self.min_intensity:
                return self.base_gain
            return Float32(0.0)
        if x <= self.min_intensity:
            return Float32(0.0)
        var w = min(Float32(1.0), (x - self.min_intensity) / span)
        return self.base_gain * w


struct MusicSection(Copyable, Movable):
    """Named musical section with tempo/meter metadata, pre-entry/post-exit beats, and vertical stem tracks."""
    var name: String
    var bpm: Float32
    var beats_per_bar: Int
    var length_beats: Float32
    var pre_entry_beats: Float32
    var post_exit_beats: Float32
    var stems: List[MusicStemTrack]

    def __init__(
        out self,
        name: String = "",
        bpm: Float32 = 120.0,
        beats_per_bar: Int = 4,
        length_beats: Float32 = 16.0,
        pre_entry_beats: Float32 = 0.0,
        post_exit_beats: Float32 = 0.0,
    ):
        self.name = name
        self.bpm = _md_pos(bpm, Float32(120.0))
        self.beats_per_bar = max(1, beats_per_bar)
        self.length_beats = _md_pos(length_beats, Float32(16.0))
        self.pre_entry_beats = max(Float32(0.0), pre_entry_beats) if isfinite(pre_entry_beats) else Float32(0.0)
        self.post_exit_beats = max(Float32(0.0), post_exit_beats) if isfinite(post_exit_beats) else Float32(0.0)
        self.stems = List[MusicStemTrack]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.bpm = copy.bpm
        self.beats_per_bar = copy.beats_per_bar
        self.length_beats = copy.length_beats
        self.pre_entry_beats = copy.pre_entry_beats
        self.post_exit_beats = copy.post_exit_beats
        self.stems = copy.stems.copy()

    def add_stem(
        mut self,
        name: String,
        asset_id: Int,
        min_intensity: Float32 = 0.0,
        max_intensity: Float32 = 1.0,
        base_gain: Float32 = 1.0,
    ):
        self.stems.append(MusicStemTrack(name, asset_id, min_intensity, max_intensity, base_gain))


struct MusicStinger(Copyable, ImplicitlyCopyable, Movable):
    """Beat-quantized one-shot musical stinger queued on `MusicDirector`."""
    var asset_id: Int
    var gain: Float32
    var trigger_beat: Float64
    var bus_id: Int
    var fired: Bool

    def __init__(
        out self,
        asset_id: Int = -1,
        gain: Float32 = 1.0,
        trigger_beat: Float64 = 0.0,
        bus_id: Int = BUS_MUSIC,
    ):
        self.asset_id = asset_id
        self.gain = max(Float32(0.0), gain) if isfinite(gain) else Float32(1.0)
        self.trigger_beat = trigger_beat
        self.bus_id = bus_id
        self.fired = False


struct _FadingStem(Copyable, ImplicitlyCopyable, Movable):
    var handle: SoundHandle
    var start_gain: Float32
    var elapsed_sec: Float32
    var duration_sec: Float32
    var start_sample_frame: Int64

    def __init__(
        out self,
        handle: SoundHandle = SoundHandle(),
        start_gain: Float32 = 1.0,
        duration_sec: Float32 = 0.5,
        start_sample_frame: Int64 = 0,
    ):
        self.handle = handle
        self.start_gain = start_gain
        self.elapsed_sec = Float32(0.0)
        self.duration_sec = max(Float32(0.001), duration_sec)
        self.start_sample_frame = start_sample_frame


struct MusicDirector(Copyable, Movable):
    """Interactive beat/bar-quantized recorded-stem music engine."""
    var sections: List[MusicSection]
    var active_section: Int
    var pending_section: Int
    var transition_beat: Float64
    var transition_crossfade_beats: Float32
    var playing: Bool
    var bpm: Float32
    var beats_per_bar: Int
    var current_beat: Float64
    var elapsed_sec: Float64
    var intensity: Float32
    var target_intensity: Float32
    var intensity_slew_per_sec: Float32
    var master_gain: Float32
    var bus_id: Int
    var stingers: List[MusicStinger]
    var fading_out: List[_FadingStem]
    var section_fade_in_elapsed: Float32
    var section_fade_in_duration: Float32
    var section_transitions_completed: Int
    var stingers_fired: Int
    # Sample-accurate RT AudioClock & unified Cycles / beat_sync timeline state
    var use_rt_clock: Bool
    var last_rt_sample_frame: Int64
    var section_beat_pos: Float64
    var section_loop_count: Int
    var linked_cycles_stem_id: Int
    var beat_clock: LiveBeatClock
    var last_beat_window: BeatWindowState
    var last_launch_sample_frame: Int64
    # Deferred sample-accurate transition commit (pre-scheduled at 100 ms lookahead, committed at `target_sf`)
    var transition_scheduled: Bool
    var transition_target_sf: Int64
    var transition_target_beat: Float64
    var transition_next_section: Int
    var transition_fade_sec: Float32

    def __init__(out self, bpm: Float32 = 120.0, beats_per_bar: Int = 4, bus_id: Int = BUS_MUSIC):
        self.sections = List[MusicSection]()
        self.active_section = -1
        self.pending_section = -1
        self.transition_beat = 0.0
        self.transition_crossfade_beats = Float32(2.0)
        self.playing = False
        self.bpm = _md_pos(bpm, Float32(120.0))
        self.beats_per_bar = max(1, beats_per_bar)
        self.current_beat = 0.0
        self.elapsed_sec = 0.0
        self.intensity = Float32(0.0)
        self.target_intensity = Float32(0.0)
        self.intensity_slew_per_sec = Float32(1.5)
        self.master_gain = Float32(1.0)
        self.bus_id = bus_id
        self.stingers = List[MusicStinger]()
        self.fading_out = List[_FadingStem]()
        self.section_fade_in_elapsed = Float32(0.0)
        self.section_fade_in_duration = Float32(0.0)
        self.section_transitions_completed = 0
        self.stingers_fired = 0
        self.use_rt_clock = True
        self.last_rt_sample_frame = 0
        self.section_beat_pos = 0.0
        self.section_loop_count = 0
        self.linked_cycles_stem_id = -1
        self.beat_clock = LiveBeatClock(48000, self.bpm, self.beats_per_bar, 0)
        self.last_beat_window = BeatWindowState()
        self.last_launch_sample_frame = 0
        self.transition_scheduled = False
        self.transition_target_sf = 0
        self.transition_target_beat = 0.0
        self.transition_next_section = -1
        self.transition_fade_sec = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.sections = copy.sections.copy()
        self.active_section = copy.active_section
        self.pending_section = copy.pending_section
        self.transition_beat = copy.transition_beat
        self.transition_crossfade_beats = copy.transition_crossfade_beats
        self.playing = copy.playing
        self.bpm = copy.bpm
        self.beats_per_bar = copy.beats_per_bar
        self.current_beat = copy.current_beat
        self.elapsed_sec = copy.elapsed_sec
        self.intensity = copy.intensity
        self.target_intensity = copy.target_intensity
        self.intensity_slew_per_sec = copy.intensity_slew_per_sec
        self.master_gain = copy.master_gain
        self.bus_id = copy.bus_id
        self.stingers = copy.stingers.copy()
        self.fading_out = copy.fading_out.copy()
        self.section_fade_in_elapsed = copy.section_fade_in_elapsed
        self.section_fade_in_duration = copy.section_fade_in_duration
        self.section_transitions_completed = copy.section_transitions_completed
        self.stingers_fired = copy.stingers_fired
        self.use_rt_clock = copy.use_rt_clock
        self.last_rt_sample_frame = copy.last_rt_sample_frame
        self.section_beat_pos = copy.section_beat_pos
        self.section_loop_count = copy.section_loop_count
        self.linked_cycles_stem_id = copy.linked_cycles_stem_id
        self.beat_clock = copy.beat_clock
        self.last_beat_window = copy.last_beat_window
        self.last_launch_sample_frame = copy.last_launch_sample_frame
        self.transition_scheduled = copy.transition_scheduled
        self.transition_target_sf = copy.transition_target_sf
        self.transition_target_beat = copy.transition_target_beat
        self.transition_next_section = copy.transition_next_section
        self.transition_fade_sec = copy.transition_fade_sec

    def attach_cycles_stem(mut self, stem_id: Int):
        """Links a `CyclesStemNode` onto `MusicDirector`'s unified musical tempo/clock."""
        self.linked_cycles_stem_id = stem_id

    def add_section(mut self, var section: MusicSection) -> Int:
        var idx = len(self.sections)
        self.sections.append(section^)
        return idx

    def find_section(self, name: String) -> Int:
        for i in range(len(self.sections)):
            if self.sections[i].name == name:
                return i
        return -1

    def current_bar(self) -> Int:
        return Int(floor(self.current_beat / Float64(max(1, self.beats_per_bar))))

    def beat_in_bar(self) -> Float64:
        var bpb = Float64(max(1, self.beats_per_bar))
        return self.current_beat - floor(self.current_beat / bpb) * bpb

    def next_quantized_beat(self, quantize_beats: Float32) -> Float64:
        var q = Float64(quantize_beats)
        if not isfinite(quantize_beats) or q <= 0.0:
            return self.current_beat
        var next_grid = ceil((self.current_beat + 1.0e-6) / q) * q
        return max(self.current_beat, next_grid)

    def set_intensity(mut self, value: Float32, immediate: Bool = False):
        self.target_intensity = _md_clamp01(value)
        if immediate:
            self.intensity = self.target_intensity

    def start_section(mut self, mut server: AudioServer, name: String) -> Bool:
        """Starts playback immediately on the named section."""
        var idx = self.find_section(name)
        if idx < 0:
            return False
        self._stop_section_stems(server, self.active_section, Float32(0.05))
        self.active_section = idx
        self.pending_section = -1
        self.bpm = self.sections[idx].bpm
        self.beats_per_bar = self.sections[idx].beats_per_bar
        self.playing = True
        self._launch_section_stems(server, idx, Float32(0.05))
        return True

    def request_section(
        mut self,
        name: String,
        quantize_beats: Float32 = -1.0,
        crossfade_beats: Float32 = 2.0,
    ) -> Bool:
        """Queues a horizontal transition to `name` on the next bar (`quantize_beats < 0`) or beat grid."""
        var idx = self.find_section(name)
        if idx < 0:
            return False
        var q = Float32(self.beats_per_bar) if quantize_beats < Float32(0.0) else quantize_beats
        self.pending_section = idx
        self.transition_beat = self.next_quantized_beat(q)
        self.transition_crossfade_beats = max(Float32(0.0), crossfade_beats) if isfinite(crossfade_beats) else Float32(2.0)
        return True

    def queue_stinger(
        mut self,
        asset_id: Int,
        quantize_beats: Float32 = 1.0,
        gain: Float32 = 1.0,
    ) -> Float64:
        """Queues a one-shot stinger aligned to `quantize_beats`; returns scheduled beat."""
        var target_b = self.next_quantized_beat(quantize_beats)
        self.stingers.append(MusicStinger(asset_id, gain, target_b, self.bus_id))
        return target_b

    def stop(mut self, mut server: AudioServer, fade_sec: Float32 = 0.25):
        self._stop_section_stems(server, self.active_section, fade_sec, Int64(0))
        if self.transition_scheduled and self.transition_next_section >= 0:
            self._stop_section_stems(server, self.transition_next_section, Float32(0.0), Int64(0))
        self.playing = False
        self.pending_section = -1
        self.transition_scheduled = False
        self.transition_next_section = -1
        self.section_fade_in_elapsed = Float32(0.0)
        self.section_fade_in_duration = Float32(0.0)
        self.stingers.clear()

    def _preschedule_section_stems(
        mut self,
        mut server: AudioServer,
        sec_idx: Int,
        fade_in_sec: Float32,
        launch_sf: Int64,
    ):
        """Pre-schedules incoming section stems at sample-accurate `launch_sf` without
        prematurely resetting `beat_clock` or mutating `active_section`."""
        if sec_idx < 0 or sec_idx >= len(self.sections):
            return
        var dur = max(Float32(0.0), fade_in_sec) if isfinite(fade_in_sec) else Float32(0.0)
        var use_fade = dur > Float32(0.01)
        self.last_launch_sample_frame = launch_sf
        var n_stems = len(self.sections[sec_idx].stems)
        for i in range(n_stems):
            var g = self.sections[sec_idx].stems[i].evaluate_gain(self.intensity) * self.master_gain
            var start_g = Float32(0.0) if use_fade else g
            self.sections[sec_idx].stems[i].target_gain = g
            self.sections[sec_idx].stems[i].current_gain = start_g
            var aid = self.sections[sec_idx].stems[i].asset_id
            if aid >= 0:
                self.sections[sec_idx].stems[i].handle = server.play_2d_at(
                    aid, launch_sf, start_g, Float32(1.0), Float32(0.0), self.bus_id, True, True
                )
            else:
                self.sections[sec_idx].stems[i].handle = SoundHandle()

    def _launch_section_stems(
        mut self,
        mut server: AudioServer,
        sec_idx: Int,
        fade_in_sec: Float32 = 0.05,
        target_sample_frame: Int64 = 0,
    ):
        if sec_idx < 0 or sec_idx >= len(self.sections):
            return
        var dur = max(Float32(0.0), fade_in_sec) if isfinite(fade_in_sec) else Float32(0.0)
        var use_fade = dur > Float32(0.01)
        self.section_fade_in_elapsed = Float32(0.0)
        self.section_fade_in_duration = dur if use_fade else Float32(0.0)
        self.section_beat_pos = 0.0
        var launch_sf = target_sample_frame if target_sample_frame > Int64(0) else server.rt_sample_frame()
        self.beat_clock = LiveBeatClock(server.sample_rate, self.bpm, self.beats_per_bar, launch_sf)
        if self.linked_cycles_stem_id >= 0:
            _ = server.sync_cycles_stem_phase(
                self.linked_cycles_stem_id,
                Float64(0.0),
                self.bpm / (Float32(60.0) * Float32(max(1, self.beats_per_bar))),
            )
        self._preschedule_section_stems(server, sec_idx, fade_in_sec, launch_sf)

    def _stop_section_stems(
        mut self,
        mut server: AudioServer,
        sec_idx: Int,
        fade_sec: Float32,
        start_sample_frame: Int64 = 0,
    ):
        if sec_idx < 0 or sec_idx >= len(self.sections):
            return
        var n_stems = len(self.sections[sec_idx].stems)
        for i in range(n_stems):
            var h = self.sections[sec_idx].stems[i].handle
            if h.is_valid():
                if fade_sec <= Float32(0.01):
                    _ = server.stop_sound(h, Float32(0.0))
                else:
                    self.fading_out.append(
                        _FadingStem(
                            h,
                            self.sections[sec_idx].stems[i].current_gain,
                            fade_sec,
                            start_sample_frame,
                        )
                    )
            self.sections[sec_idx].stems[i].handle = SoundHandle()

    def update(mut self, mut server: AudioServer, dt_sec: Float32):
        """Advances the musical clock (locked to RT `AudioClock` when quanta advance, with frame-dt
        fallback for headless unit tests), honors `MusicSection.length_beats`/`pre_entry_beats`/`post_exit_beats`,
        defers `beat_clock` reset & outgoing `_FadingStem` crossfades from lookahead to exact `target_sf`,
        and phase-locks `linked_cycles_stem_id`."""
        var dt = max(Float32(0.0), dt_sec) if isfinite(dt_sec) else Float32(0.0)
        var cur_rt_sf = server.rt_sample_frame()
        if self.use_rt_clock and cur_rt_sf > self.last_rt_sample_frame and server.sample_rate > 0:
            var delta_sf = cur_rt_sf - self.last_rt_sample_frame
            dt = Float32(Float64(delta_sf) / Float64(server.sample_rate))
        self.last_rt_sample_frame = cur_rt_sf

        if not self.playing:
            self._advance_fades(server, dt, cur_rt_sf)
            return

        # 1. Advance musical clock (zero-jitter RT AudioClock synced)
        var beats_per_sec = Float64(self.bpm) / 60.0
        var d_beats = Float64(dt) * beats_per_sec
        self.elapsed_sec += Float64(dt)
        self.current_beat += d_beats
        self.section_beat_pos += d_beats
        if self.active_section >= 0 and self.active_section < len(self.sections):
            var sec_len = Float64(self.sections[self.active_section].length_beats)
            if sec_len > 0.0 and self.section_beat_pos >= sec_len:
                var wraps = Int(floor(self.section_beat_pos / sec_len))
                self.section_loop_count += wraps
                self.section_beat_pos -= Float64(wraps) * sec_len
        self.beat_clock.sample_rate = server.sample_rate
        self.beat_clock.bpm = self.bpm
        self.beat_clock.beats_per_bar = self.beats_per_bar
        if cur_rt_sf > Int64(0):
            self.last_beat_window = self.beat_clock.evaluate_at_sample(cur_rt_sf)
        else:
            var syn_sf = self.beat_clock.beat_to_sample_frame(self.current_beat)
            self.last_beat_window = self.beat_clock.evaluate_at_sample(syn_sf)

        # 2. Slew intensity
        if self.intensity != self.target_intensity:
            var step = self.intensity_slew_per_sec * dt
            if step <= Float32(0.0) or self.intensity_slew_per_sec <= Float32(0.0):
                self.intensity = self.target_intensity
            elif self.intensity < self.target_intensity:
                self.intensity = min(self.target_intensity, self.intensity + step)
            else:
                self.intensity = max(self.target_intensity, self.intensity - step)

        # 3a. Pre-schedule horizontal section transition with 100 ms lookahead + pre_entry_beats
        #     (keeps beat_clock and outgoing stems untouched until sample-accurate `target_sf`!)
        var lookahead_sec = Float64(0.100)
        var lookahead_beats = lookahead_sec * beats_per_sec
        if self.pending_section >= 0 and not self.transition_scheduled:
            var next_sec = self.pending_section
            var pre_b = Float64(self.sections[next_sec].pre_entry_beats) if next_sec < len(self.sections) else 0.0
            if (self.current_beat + lookahead_beats + pre_b) >= self.transition_beat:
                var post_b = (
                    Float64(self.sections[self.active_section].post_exit_beats)
                    if (self.active_section >= 0 and self.active_section < len(self.sections))
                    else 0.0
                )
                var fade_sec = Float32(
                    (Float64(self.transition_crossfade_beats) + post_b) / max(0.01, beats_per_sec)
                )
                var target_sf = self.beat_clock.beat_to_sample_frame(self.transition_beat)
                if cur_rt_sf > target_sf:
                    target_sf = cur_rt_sf
                var pre_sf = Int64(pre_b / max(0.01, beats_per_sec) * Float64(max(8000, server.sample_rate)))
                var launch_sf = target_sf - pre_sf
                if launch_sf < cur_rt_sf:
                    launch_sf = cur_rt_sf
                self._preschedule_section_stems(server, next_sec, fade_sec, launch_sf)
                self.transition_scheduled = True
                self.transition_target_sf = target_sf
                self.transition_target_beat = self.transition_beat
                self.transition_next_section = next_sec
                self.transition_fade_sec = fade_sec
                self.pending_section = -1

        # 3b. Sample-accurate transition commit at `target_sf`: now reset beat_clock, swap section,
        #     start outgoing `_FadingStem` crossfade, and phase-lock linked CyclesStemNode!
        if self.transition_scheduled:
            var boundary_hit = (
                cur_rt_sf >= self.transition_target_sf
                if cur_rt_sf > Int64(0)
                else self.current_beat >= self.transition_target_beat
            )
            if boundary_hit:
                var commit_sf = self.transition_target_sf
                var fade_sec = self.transition_fade_sec
                self._stop_section_stems(server, self.active_section, fade_sec, commit_sf)
                self.active_section = self.transition_next_section
                self.transition_scheduled = False
                self.transition_next_section = -1
                self.bpm = self.sections[self.active_section].bpm
                self.beats_per_bar = self.sections[self.active_section].beats_per_bar
                self.section_beat_pos = 0.0
                var use_fade = fade_sec > Float32(0.01)
                self.section_fade_in_elapsed = Float32(0.0)
                self.section_fade_in_duration = fade_sec if use_fade else Float32(0.0)
                self.beat_clock = LiveBeatClock(server.sample_rate, self.bpm, self.beats_per_bar, commit_sf)
                if self.linked_cycles_stem_id >= 0:
                    _ = server.sync_cycles_stem_phase(
                        self.linked_cycles_stem_id,
                        Float64(0.0),
                        self.bpm / (Float32(60.0) * Float32(max(1, self.beats_per_bar))),
                    )
                self.section_transitions_completed += 1

        # 4. Pre-schedule beat-quantized stingers with 100 ms lookahead via `beat_to_sample_frame`
        var keep_stingers = List[MusicStinger]()
        for i in range(len(self.stingers)):
            var st = self.stingers[i]
            if not st.fired and (self.current_beat + lookahead_beats) >= st.trigger_beat:
                var st_sf = self.beat_clock.beat_to_sample_frame(st.trigger_beat)
                if cur_rt_sf > st_sf:
                    st_sf = cur_rt_sf
                if st.asset_id >= 0:
                    _ = server.play_2d_at(
                        st.asset_id,
                        st_sf,
                        st.gain * self.master_gain,
                        Float32(1.0),
                        Float32(0.0),
                        st.bus_id,
                        False,
                        True,
                    )
                self.stingers_fired += 1
            else:
                keep_stingers.append(st)
        self.stingers = keep_stingers^

        # 5. Update active section vertical stem gains (equal-power sin() fade-in ramp)
        var fade_in_scale = Float32(1.0)
        var in_section_fade = False
        if self.section_fade_in_duration > Float32(0.0):
            self.section_fade_in_elapsed = min(
                self.section_fade_in_duration, self.section_fade_in_elapsed + dt
            )
            var u_in = self.section_fade_in_elapsed / self.section_fade_in_duration
            fade_in_scale = sin(u_in * Float32(DSP_PI) * Float32(0.5))
            in_section_fade = True
            if self.section_fade_in_elapsed >= self.section_fade_in_duration:
                self.section_fade_in_duration = Float32(0.0)

        if self.active_section >= 0 and self.active_section < len(self.sections):
            var n_stems = len(self.sections[self.active_section].stems)
            for i in range(n_stems):
                var target_g = self.sections[self.active_section].stems[i].evaluate_gain(self.intensity) * self.master_gain
                self.sections[self.active_section].stems[i].target_gain = target_g
                var cur_g = self.sections[self.active_section].stems[i].current_gain
                var new_g: Float32
                if in_section_fade:
                    new_g = target_g * fade_in_scale
                else:
                    var blend = min(Float32(1.0), dt * Float32(6.0))
                    new_g = cur_g + (target_g - cur_g) * blend
                self.sections[self.active_section].stems[i].current_gain = new_g
                var h = self.sections[self.active_section].stems[i].handle
                if h.is_valid() and abs(new_g - cur_g) > Float32(1.0e-4):
                    _ = server.set_voice_params(h, new_g, Float32(1.0), Float32(-1.0))

        self._advance_fades(server, dt, cur_rt_sf)

    def _advance_fades(mut self, mut server: AudioServer, dt: Float32, cur_rt_sf: Int64 = 0):
        if len(self.fading_out) == 0:
            return
        var keep = List[_FadingStem]()
        for i in range(len(self.fading_out)):
            var f = self.fading_out[i]
            if f.start_sample_frame > Int64(0) and cur_rt_sf > Int64(0) and cur_rt_sf < f.start_sample_frame:
                keep.append(f)
                continue
            f.elapsed_sec += dt
            var u = min(Float32(1.0), f.elapsed_sec / f.duration_sec)
            # Equal-power cos() fade-out pairs with sin() fade-in (0 dB constant-power crossfade)
            var g = f.start_gain * cos(u * Float32(DSP_PI) * Float32(0.5))
            if u >= Float32(1.0):
                _ = server.stop_sound(f.handle, Float32(0.0))
            else:
                _ = server.set_voice_params(f.handle, g, Float32(1.0), Float32(-1.0))
                keep.append(f)
        self.fading_out = keep^


struct MusicDirectorResource(Resource, Movable):
    """ECS `Resource` wrapping `MusicDirector` for interactive adaptive score playback."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.audio.MusicDirectorResource")
    var director: MusicDirector

    def __init__(out self, bpm: Float32 = 120.0, beats_per_bar: Int = 4):
        self.director = MusicDirector(bpm, beats_per_bar)


def _sys_music_director_update(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var md_opt = resources.get_ptr_mut[MusicDirectorResource]()
    var srv_opt = resources.get_ptr_mut[AudioServer]()
    if not md_opt or not srv_opt:
        return
    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt:
        dt = ft_opt.value()[unsafe_offset=0].delta_seconds
    md_opt.value()[unsafe_offset=0].director.update(srv_opt.value()[unsafe_offset=0], dt)


struct MusicDirectorPlugin(EnginePlugin, Copyable, ImplicitlyCopyable, Movable):
    """Installs `MusicDirectorResource` and its parallel-safe `STAGE_LAST` clock/stem system."""

    def __init__(out self):
        pass

    def build(self, mut app: EngineApp):
        if not app.resources.has[MusicDirectorResource]():
            app.insert_resource[MusicDirectorResource](MusicDirectorResource())
        if app.has_system(STAGE_LAST, "flint.audio.music_director"):
            return
        var r_reads = List[UInt64]()
        r_reads.append(FrameTime.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(MusicDirectorResource.RESOURCE_ID)
        r_writes.append(AudioServer.RESOURCE_ID)
        _ = app.add_system(
            STAGE_LAST,
            "flint.audio.music_director",
            _sys_music_director_update,
            exclusive=False,
            res_reads=r_reads,
            res_writes=r_writes,
        )
