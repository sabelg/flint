"""Declarative Keyframe Timeline, Easing Curves & Beat-Grid Sequencer (`flint.studio.video_timeline`).

Pure-Mojo 1.2 programmatic video timing engine adapted from *dmtrKovalenko/fframes*
(MIT): stateless random-access `eval(frame_index)` over multi-segment keyframe
tracks, 2D transforms, RGBA8 color tracks, 12 easing curves, beat-grid pulses,
and multi-scene timelines.
"""
from std.collections import List
from std.math import cos, exp, floor, max, min, pow


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530

# 12 Easing Curves
comptime EASE_LINEAR: Int = 0
comptime EASE_IN_QUAD: Int = 1
comptime EASE_OUT_QUAD: Int = 2
comptime EASE_IN_OUT_QUAD: Int = 3
comptime EASE_IN_CUBIC: Int = 4
comptime EASE_OUT_CUBIC: Int = 5
comptime EASE_IN_OUT_CUBIC: Int = 6
comptime EASE_IN_EXPO: Int = 7
comptime EASE_OUT_EXPO: Int = 8
comptime EASE_OUT_BACK: Int = 9
comptime EASE_SPRING: Int = 10
comptime EASE_STEP: Int = 11


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


def eval_easing(kind: Int, t_in: Float32) -> Float32:
    """Evaluates normalized easing curve for `t` in `[0, 1]`."""
    var t = _clamp01(t_in)
    if kind == EASE_LINEAR:
        return t
    if kind == EASE_IN_QUAD:
        return t * t
    if kind == EASE_OUT_QUAD:
        var u = Float32(1.0) - t
        return Float32(1.0) - u * u
    if kind == EASE_IN_OUT_QUAD:
        if t < Float32(0.5):
            return Float32(2.0) * t * t
        var u = Float32(-2.0) * t + Float32(2.0)
        return Float32(1.0) - u * u * Float32(0.5)
    if kind == EASE_IN_CUBIC:
        return t * t * t
    if kind == EASE_OUT_CUBIC:
        var u = Float32(1.0) - t
        return Float32(1.0) - u * u * u
    if kind == EASE_IN_OUT_CUBIC:
        if t < Float32(0.5):
            return Float32(4.0) * t * t * t
        var u = Float32(-2.0) * t + Float32(2.0)
        return Float32(1.0) - u * u * u * Float32(0.5)
    if kind == EASE_IN_EXPO:
        return Float32(0.0) if t <= Float32(0.0) else pow(Float32(2.0), Float32(10.0) * t - Float32(10.0))
    if kind == EASE_OUT_EXPO:
        return Float32(1.0) if t >= Float32(1.0) else Float32(1.0) - pow(Float32(2.0), Float32(-10.0) * t)
    if kind == EASE_OUT_BACK:
        var c1 = Float32(1.70158)
        var c3 = c1 + Float32(1.0)
        var u = t - Float32(1.0)
        return Float32(1.0) + c3 * u * u * u + c1 * u * u
    if kind == EASE_SPRING:
        if t <= Float32(0.0):
            return Float32(0.0)
        if t >= Float32(1.0):
            return Float32(1.0)
        return Float32(1.0) - exp(Float32(-6.5) * t) * cos(Float32(12.5) * t)
    if kind == EASE_STEP:
        return Float32(1.0) if t >= Float32(1.0) else Float32(0.0)
    return t


@fieldwise_init
struct FrameClock(Copyable, ImplicitlyCopyable, Movable):
    """Stateless per-frame clock passed to pure `render_frame(clock)` functions."""
    var index: Int
    var fps: Int
    var total_frames: Int

    @always_inline
    def seconds(self) -> Float32:
        return Float32(self.index) / Float32(max(1, self.fps))

    @always_inline
    def duration_seconds(self) -> Float32:
        return Float32(self.total_frames) / Float32(max(1, self.fps))

    @always_inline
    def progress(self) -> Float32:
        if self.total_frames <= 1:
            return Float32(0.0)
        return _clamp01(Float32(self.index) / Float32(self.total_frames - 1))


@fieldwise_init
struct BeatGrid(Copyable, ImplicitlyCopyable, Movable):
    """BPM-synchronized beat grid for audio-locked motion graphics."""
    var bpm: Float32
    var offset_s: Float32

    @always_inline
    def beat_at(self, sec: Float32) -> Float32:
        return max(Float32(0.0), sec - self.offset_s) * (max(Float32(1.0), self.bpm) / Float32(60.0))

    @always_inline
    def beat_index(self, sec: Float32) -> Int:
        return Int(floor(self.beat_at(sec)))

    @always_inline
    def bar_index(self, sec: Float32, beats_per_bar: Int = 4) -> Int:
        return self.beat_index(sec) // max(1, beats_per_bar)

    @always_inline
    def beat_pulse(self, sec: Float32, decay: Float32 = Float32(6.0)) -> Float32:
        """Returns `1.0` exactly on each beat and decays smoothly toward `0.0`."""
        var b = self.beat_at(sec)
        var frac = b - floor(b)
        return exp(-decay * frac)


@fieldwise_init
struct KeyframeSegment(Copyable, ImplicitlyCopyable, Movable):
    var t0: Float32
    var t1: Float32
    var v0: Float32
    var v1: Float32
    var easing: Int


struct KeyframeTrack(Copyable, Movable):
    """Declarative multi-segment scalar animation track (`at t0 => t1, v0 => v1, easing`)."""
    var default_value: Float32
    var segments: List[KeyframeSegment]

    def __init__(out self, default_value: Float32 = Float32(0.0)):
        self.default_value = default_value
        self.segments = List[KeyframeSegment]()

    def at(mut self, t0: Float32, t1: Float32, v0: Float32, v1: Float32, easing: Int = EASE_OUT_CUBIC):
        self.segments.append(KeyframeSegment(t0, max(t0 + Float32(1e-5), t1), v0, v1, easing))

    def eval(self, sec: Float32) -> Float32:
        var n = len(self.segments)
        if n == 0:
            return self.default_value
        if sec <= self.segments[0].t0:
            return self.segments[0].v0
        var last_val = self.segments[0].v0
        for i in range(n):
            var seg = self.segments[i]
            if sec < seg.t0:
                return last_val
            if sec <= seg.t1:
                var u = (sec - seg.t0) / max(Float32(1e-5), seg.t1 - seg.t0)
                var e = eval_easing(seg.easing, u)
                return seg.v0 + (seg.v1 - seg.v0) * e
            last_val = seg.v1
        return last_val


@fieldwise_init
struct Transform2D(Copyable, ImplicitlyCopyable, Movable):
    var tx: Float32
    var ty: Float32
    var sx: Float32
    var sy: Float32
    var rot_deg: Float32
    var opacity: Float32


struct Transform2DTrack(Copyable, Movable):
    var tx: KeyframeTrack
    var ty: KeyframeTrack
    var sx: KeyframeTrack
    var sy: KeyframeTrack
    var rot_deg: KeyframeTrack
    var opacity: KeyframeTrack

    def __init__(out self):
        self.tx = KeyframeTrack(Float32(0.0))
        self.ty = KeyframeTrack(Float32(0.0))
        self.sx = KeyframeTrack(Float32(1.0))
        self.sy = KeyframeTrack(Float32(1.0))
        self.rot_deg = KeyframeTrack(Float32(0.0))
        self.opacity = KeyframeTrack(Float32(1.0))

    def eval(self, sec: Float32) -> Transform2D:
        return Transform2D(
            self.tx.eval(sec),
            self.ty.eval(sec),
            self.sx.eval(sec),
            self.sy.eval(sec),
            self.rot_deg.eval(sec),
            _clamp01(self.opacity.eval(sec)),
        )


@always_inline
def lerp_argb(c0: UInt32, c1: UInt32, t_in: Float32) -> UInt32:
    var t = _clamp01(t_in)
    var inv = Float32(1.0) - t
    var a = Int(Float32((c0 >> UInt32(24)) & UInt32(0xFF)) * inv + Float32((c1 >> UInt32(24)) & UInt32(0xFF)) * t + Float32(0.5))
    var r = Int(Float32((c0 >> UInt32(16)) & UInt32(0xFF)) * inv + Float32((c1 >> UInt32(16)) & UInt32(0xFF)) * t + Float32(0.5))
    var g = Int(Float32((c0 >> UInt32(8)) & UInt32(0xFF)) * inv + Float32((c1 >> UInt32(8)) & UInt32(0xFF)) * t + Float32(0.5))
    var b = Int(Float32(c0 & UInt32(0xFF)) * inv + Float32(c1 & UInt32(0xFF)) * t + Float32(0.5))
    return (
        (UInt32(max(0, min(255, a))) << UInt32(24))
        | (UInt32(max(0, min(255, r))) << UInt32(16))
        | (UInt32(max(0, min(255, g))) << UInt32(8))
        | UInt32(max(0, min(255, b)))
    )


@fieldwise_init
struct ColorSegment(Copyable, ImplicitlyCopyable, Movable):
    var t0: Float32
    var t1: Float32
    var c0: UInt32
    var c1: UInt32
    var easing: Int


struct ColorTrack(Copyable, Movable):
    var default_color: UInt32
    var segments: List[ColorSegment]

    def __init__(out self, default_color: UInt32 = 0xFFFFFFFF):
        self.default_color = default_color
        self.segments = List[ColorSegment]()

    def at(mut self, t0: Float32, t1: Float32, c0: UInt32, c1: UInt32, easing: Int = EASE_LINEAR):
        self.segments.append(ColorSegment(t0, max(t0 + Float32(1e-5), t1), c0, c1, easing))

    def eval(self, sec: Float32) -> UInt32:
        var n = len(self.segments)
        if n == 0:
            return self.default_color
        if sec <= self.segments[0].t0:
            return self.segments[0].c0
        var last_c = self.segments[0].c0
        for i in range(n):
            var seg = self.segments[i]
            if sec < seg.t0:
                return last_c
            if sec <= seg.t1:
                var u = (sec - seg.t0) / max(Float32(1e-5), seg.t1 - seg.t0)
                return lerp_argb(seg.c0, seg.c1, eval_easing(seg.easing, u))
            last_c = seg.c1
        return last_c


@fieldwise_init
struct SceneSpan(Copyable, Movable):
    var name: String
    var start_s: Float32
    var duration_s: Float32


struct VideoSequencer(Copyable, Movable):
    """Multi-scene timeline mapping global seconds to `(scene_index, name, local_sec, local_progress)`."""
    var scenes: List[SceneSpan]

    def __init__(out self):
        self.scenes = List[SceneSpan]()

    def add_scene(mut self, name: String, duration_s: Float32):
        var start = Float32(0.0)
        if len(self.scenes) > 0:
            ref prev = self.scenes[len(self.scenes) - 1]
            start = prev.start_s + prev.duration_s
        self.scenes.append(SceneSpan(name, start, max(Float32(0.01), duration_s)))

    def total_duration(self) -> Float32:
        if len(self.scenes) == 0:
            return Float32(0.0)
        ref last = self.scenes[len(self.scenes) - 1]
        return last.start_s + last.duration_s

    def active_scene(self, sec: Float32) -> Tuple[Int, String, Float32, Float32]:
        var n = len(self.scenes)
        if n == 0:
            return (0, "empty", sec, Float32(0.0))
        for i in range(n):
            ref sc = self.scenes[i]
            if sec < sc.start_s + sc.duration_s or i == n - 1:
                var loc = max(Float32(0.0), min(sc.duration_s, sec - sc.start_s))
                return (i, sc.name, loc, _clamp01(loc / sc.duration_s))
        ref last = self.scenes[n - 1]
        return (n - 1, last.name, last.duration_s, Float32(1.0))
