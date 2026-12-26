"""Clean-Room Pure-Mojo 1.2 Unified Motion, Easing, Stagger, Timeline, FLIP & Path Engine (`flint.core.anime`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room engine; declarative API concepts adapted from
MIT-licensed `juliangarnier/anime` v4 — zero JavaScript/Node/C++ deps):
  1. Complete Easing Library + Parser (`EaseSpec`, `parse_ease`, `eval_ease`):
     - 11 families (`linear`, `quad`, `cubic`, `quart`, `quint`, `sine`, `expo`, `circ`, `back`,
       `elastic`, `bounce`) x 4 directions (`in`, `out`, `inOut`, `outIn`).
     - Exact Newton-Raphson + bisection `cubicBezier(x1, y1, x2, y2)`.
     - Analytical damped/critical/overdamped `SpringSpec` with perceptual `(duration_ms, bounce)`
       and physical `(mass, stiffness, damping, velocity)` parameterizations + exact settling time.
     - Discrete `steps(n, from_start)`, piecewise `linear(...)`, and deterministic `irregular(...)`.
  2. 1D & 2D Grid Stagger Solver (`compute_stagger_1d`, `compute_stagger_grid`):
     - `first`, `last`, `center`, or explicit index origin; Euclidean radial or X/Y axis; eased curve.
  3. Composable `AnimeTimeline` with Labels, Relative Position Expressions & Additive Blending:
     - Position strings (`"+=0.2"`, `"-=0.1"`, `"<<"`, `"<"`, `"label+=0.3"`), `loop_count`,
       `alternate` (yoyo), `playback_rate`, and `COMP_REPLACE` / `COMP_ADDITIVE` composition.
  4. `FlipLayoutAnimator`: before/after `FlipRect` delta transitions honoring reduced/instant motion.
  5. `InertiaDraggable`: bounded 2D drag with rubber-band overscroll, flick velocity decay & snapping.
  6. `MotionPath2D`, `morph_polyline`, `slice_drawable_path` & SVG visualization (`render_ease_svg`).
  7. `MotionStudioSession(Resource)` persisting active timelines inside Flint Studio ECS.
"""
from std.collections import Dict, List
from std.math import abs, atan2, cos, exp, floor, max, min, pow, sin, sqrt

from flint.app.engine_app import Resource
from flint.core.math import Vec2


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530

# Easing families
comptime EASE_FAM_LINEAR: Int = 0
comptime EASE_FAM_QUAD: Int = 1
comptime EASE_FAM_CUBIC: Int = 2
comptime EASE_FAM_QUART: Int = 3
comptime EASE_FAM_QUINT: Int = 4
comptime EASE_FAM_SINE: Int = 5
comptime EASE_FAM_EXPO: Int = 6
comptime EASE_FAM_CIRC: Int = 7
comptime EASE_FAM_BACK: Int = 8
comptime EASE_FAM_ELASTIC: Int = 9
comptime EASE_FAM_BOUNCE: Int = 10
comptime EASE_FAM_BEZIER: Int = 11
comptime EASE_FAM_SPRING: Int = 12
comptime EASE_FAM_STEPS: Int = 13
comptime EASE_FAM_IRREGULAR: Int = 14

# Easing directions
comptime EASE_DIR_IN: Int = 0
comptime EASE_DIR_OUT: Int = 1
comptime EASE_DIR_IN_OUT: Int = 2
comptime EASE_DIR_OUT_IN: Int = 3

# Stagger origins & axes
comptime STAGGER_FROM_FIRST: Int = 0
comptime STAGGER_FROM_LAST: Int = 1
comptime STAGGER_FROM_CENTER: Int = 2
comptime STAGGER_FROM_INDEX: Int = 3

comptime STAGGER_AXIS_BOTH: Int = 0
comptime STAGGER_AXIS_X: Int = 1
comptime STAGGER_AXIS_Y: Int = 2

# Timeline composition modes
comptime COMP_REPLACE: Int = 0
comptime COMP_ADDITIVE: Int = 1


@always_inline
def _clamp01(t: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), t))


def _fmt_f2(v: Float32) -> String:
    var scaled = Int(Float64(v) * 100.0 + (0.5 if v >= Float32(0.0) else -0.5))
    var neg = scaled < 0
    var a = -scaled if neg else scaled
    var whole = a // 100
    var frac = a % 100
    var fs = ("0" + String(frac)) if frac < 10 else String(frac)
    return ("-" if neg else "") + String(whole) + "." + fs


def _parse_f32_token(s: String, fallback: Float32) -> Float32:
    var t = String(s.strip())
    if t.byte_length() == 0:
        return fallback
    try:
        return Float32(Float64(t))
    except:
        return fallback


def _split_csv(s: String) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == 44:  # ','
            out.append(String(String(s[byte=start:i]).strip()))
            start = i + 1
    if start <= len(b):
        var tail = String(String(s[byte=start:len(b)]).strip())
        if tail.byte_length() > 0:
            out.append(tail^)
    return out^


# ---------------------------------------------------------------------------
# 1. Analytical Physical & Perceptual Spring Solver
# ---------------------------------------------------------------------------


struct SpringSpec(Copyable, ImplicitlyCopyable, Movable):
    """Analytical damped harmonic spring supporting both physical and perceptual `(duration, bounce)` specs."""

    var mass: Float32
    var stiffness: Float32
    var damping: Float32
    var velocity: Float32
    var settling_duration_s: Float32

    def __init__(
        out self,
        mass: Float32 = Float32(1.0),
        stiffness: Float32 = Float32(100.0),
        damping: Float32 = Float32(10.0),
        velocity: Float32 = Float32(0.0),
    ):
        self.mass = max(Float32(0.05), mass)
        self.stiffness = max(Float32(1.0), stiffness)
        self.damping = max(Float32(0.1), damping)
        self.velocity = velocity
        self.settling_duration_s = Float32(1.0)
        self.settling_duration_s = self._compute_settling_time()

    @staticmethod
    def perceptual(duration_s: Float32 = Float32(0.6), bounce: Float32 = Float32(0.25)) -> Self:
        """Apple/Anime v4 perceptual spring parameterization: `(duration_s, bounce in [-1, 0.95])`."""
        var d = max(Float32(0.08), min(Float32(10.0), duration_s))
        var b = max(Float32(-0.95), min(Float32(0.95), bounce))
        var w0 = _TAU / d
        var zeta = (Float32(1.0) - b) if b >= Float32(0.0) else (Float32(1.0) / max(Float32(0.05), Float32(1.0) + b))
        var k = w0 * w0
        var c = Float32(2.0) * zeta * w0
        return Self(Float32(1.0), k, c, Float32(0.0))

    def eval_at_seconds(self, t_sec: Float32) -> Float32:
        """Evaluates exact analytical spring response from 0 -> 1 at `t_sec` seconds."""
        if t_sec <= Float32(0.0):
            return Float32(0.0)
        var w0 = sqrt(self.stiffness / self.mass)
        var zeta = self.damping / (Float32(2.0) * sqrt(self.stiffness * self.mass))
        var v0 = -self.velocity
        var x: Float32
        if zeta < Float32(0.9999):
            var wd = w0 * sqrt(Float32(1.0) - zeta * zeta)
            var env = exp(-zeta * w0 * t_sec)
            var a = Float32(1.0)
            var b = (zeta * w0 + v0) / max(Float32(1e-6), wd)
            x = env * (a * cos(wd * t_sec) + b * sin(wd * t_sec))
        elif zeta <= Float32(1.0001):
            var env = exp(-w0 * t_sec)
            x = env * (Float32(1.0) + (w0 + v0) * t_sec)
        else:
            var s = w0 * sqrt(zeta * zeta - Float32(1.0))
            var r1 = -zeta * w0 + s
            var r2 = -zeta * w0 - s
            var c2 = (v0 - r1) / max(Float32(1e-6), r2 - r1)
            var c1 = Float32(1.0) - c2
            x = c1 * exp(r1 * t_sec) + c2 * exp(r2 * t_sec)
        return Float32(1.0) - x

    def _compute_settling_time(self) -> Float32:
        var step = Float32(0.01)
        var t = Float32(0.05)
        var quiet = 0
        while t < Float32(8.0):
            var v = self.eval_at_seconds(t)
            if abs(Float32(1.0) - v) < Float32(0.002):
                quiet += 1
                if quiet >= 8:
                    return t
            else:
                quiet = 0
            t += step
        return Float32(4.0)

    def eval_normalized(self, t_norm: Float32) -> Float32:
        var t = _clamp01(t_norm)
        if t <= Float32(0.0):
            return Float32(0.0)
        if t >= Float32(1.0):
            return Float32(1.0)
        return self.eval_at_seconds(t * self.settling_duration_s)


# ---------------------------------------------------------------------------
# 2. Complete Easing Engine + Cubic-Bezier + Declarative Parser
# ---------------------------------------------------------------------------


struct EaseSpec(Copyable, ImplicitlyCopyable, Movable):
    var family: Int
    var direction: Int
    var p0: Float32
    var p1: Float32
    var p2: Float32
    var p3: Float32
    var spring: SpringSpec

    def __init__(
        out self,
        family: Int = EASE_FAM_OUT_DEFAULT(),
        direction: Int = EASE_DIR_OUT,
        p0: Float32 = Float32(0.0),
        p1: Float32 = Float32(0.0),
        p2: Float32 = Float32(0.0),
        p3: Float32 = Float32(0.0),
        spring: SpringSpec = SpringSpec(),
    ):
        self.family = family
        self.direction = direction
        self.p0 = p0
        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.spring = spring

    @staticmethod
    def cubic_bezier(x1: Float32, y1: Float32, x2: Float32, y2: Float32) -> Self:
        return Self(
            EASE_FAM_BEZIER,
            EASE_DIR_IN_OUT,
            _clamp01(x1),
            y1,
            _clamp01(x2),
            y2,
        )

    @staticmethod
    def from_spring(sp: SpringSpec) -> Self:
        return Self(EASE_FAM_SPRING, EASE_DIR_OUT, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), sp)

    @staticmethod
    def steps(count: Int, from_start: Bool = False) -> Self:
        return Self(EASE_FAM_STEPS, EASE_DIR_OUT, Float32(max(1, count)), Float32(1.0) if from_start else Float32(0.0))

    @staticmethod
    def irregular(count: Int = 10, randomness: Float32 = Float32(1.0), seed: Int = 42) -> Self:
        return Self(EASE_FAM_IRREGULAR, EASE_DIR_OUT, Float32(max(2, count)), _clamp01(randomness), Float32(seed))


def EASE_FAM_OUT_DEFAULT() -> Int:
    return EASE_FAM_QUAD


@always_inline
def _bezier_sample(a: Float32, b: Float32, t: Float32) -> Float32:
    var c = Float32(3.0) * a
    var bv = Float32(3.0) * (b - a) - c
    var av = Float32(1.0) - c - bv
    return ((av * t + bv) * t + c) * t


@always_inline
def _bezier_deriv(a: Float32, b: Float32, t: Float32) -> Float32:
    var c = Float32(3.0) * a
    var bv = Float32(3.0) * (b - a) - c
    var av = Float32(1.0) - c - bv
    return (Float32(3.0) * av * t + Float32(2.0) * bv) * t + c


def eval_cubic_bezier(x1: Float32, y1: Float32, x2: Float32, y2: Float32, x_in: Float32) -> Float32:
    var x = _clamp01(x_in)
    if x <= Float32(0.0):
        return Float32(0.0)
    if x >= Float32(1.0):
        return Float32(1.0)
    var t = x
    for _ in range(8):
        var err = _bezier_sample(x1, x2, t) - x
        if abs(err) < Float32(1e-6):
            break
        var d = _bezier_deriv(x1, x2, t)
        if abs(d) < Float32(1e-6):
            break
        t = _clamp01(t - err / d)
    # Bisection safety fallback if Newton did not converge tightly
    if abs(_bezier_sample(x1, x2, t) - x) > Float32(1e-4):
        var lo = Float32(0.0)
        var hi = Float32(1.0)
        t = x
        for _ in range(16):
            var xm = _bezier_sample(x1, x2, t)
            if xm < x:
                lo = t
            else:
                hi = t
            t = (lo + hi) * Float32(0.5)
    return _bezier_sample(y1, y2, t)


def _eval_bounce_out(t: Float32) -> Float32:
    var n1 = Float32(7.5625)
    var d1 = Float32(2.75)
    if t < Float32(1.0) / d1:
        return n1 * t * t
    elif t < Float32(2.0) / d1:
        var u = t - Float32(1.5) / d1
        return n1 * u * u + Float32(0.75)
    elif t < Float32(2.5) / d1:
        var u = t - Float32(2.25) / d1
        return n1 * u * u + Float32(0.9375)
    var u = t - Float32(2.625) / d1
    return n1 * u * u + Float32(0.984375)


def _eval_in_core(family: Int, t: Float32, p0: Float32, p1: Float32) -> Float32:
    if family == EASE_FAM_LINEAR:
        return t
    if family == EASE_FAM_QUAD:
        return t * t
    if family == EASE_FAM_CUBIC:
        return t * t * t
    if family == EASE_FAM_QUART:
        var t2 = t * t
        return t2 * t2
    if family == EASE_FAM_QUINT:
        var t2 = t * t
        return t2 * t2 * t
    if family == EASE_FAM_SINE:
        return Float32(1.0) - cos(t * _PI * Float32(0.5))
    if family == EASE_FAM_EXPO:
        return Float32(0.0) if t <= Float32(0.0) else pow(Float32(2.0), Float32(10.0) * (t - Float32(1.0)))
    if family == EASE_FAM_CIRC:
        return Float32(1.0) - sqrt(max(Float32(0.0), Float32(1.0) - t * t))
    if family == EASE_FAM_BACK:
        var s = p0 if p0 > Float32(0.0) else Float32(1.70158)
        return t * t * ((s + Float32(1.0)) * t - s)
    if family == EASE_FAM_ELASTIC:
        if t <= Float32(0.0):
            return Float32(0.0)
        if t >= Float32(1.0):
            return Float32(1.0)
        var amp = max(Float32(1.0), p0 if p0 > Float32(0.0) else Float32(1.0))
        var per = max(Float32(0.05), p1 if p1 > Float32(0.0) else Float32(0.3))
        var s = per / _TAU * Float32(1.5707963)
        return -(amp * pow(Float32(2.0), Float32(10.0) * (t - Float32(1.0))) * sin(((t - Float32(1.0)) - s) * _TAU / per))
    if family == EASE_FAM_BOUNCE:
        return Float32(1.0) - _eval_bounce_out(Float32(1.0) - t)
    return t


def _irreg_hash(idx: Int, seed: Int) -> Float32:
    var h = UInt32(((idx * 73856093) ^ (seed * 19349663) ^ 0x9E3779B9) & 0x7FFFFFFF)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return Float32(h & UInt32(0x00FFFFFF)) / Float32(16777215.0)


def eval_ease(spec: EaseSpec, t_in: Float32) -> Float32:
    """Evaluates any `EaseSpec` at normalized progress `t_in` in `[0, 1]`."""
    var t = _clamp01(t_in)
    if spec.family == EASE_FAM_LINEAR:
        return t
    if spec.family == EASE_FAM_BEZIER:
        return eval_cubic_bezier(spec.p0, spec.p1, spec.p2, spec.p3, t)
    if spec.family == EASE_FAM_SPRING:
        return spec.spring.eval_normalized(t)
    if spec.family == EASE_FAM_STEPS:
        var n = max(1, Int(spec.p0))
        var from_start = spec.p1 > Float32(0.5)
        if t >= Float32(1.0):
            return Float32(1.0)
        var step_i = Int(floor(t * Float32(n))) + (1 if from_start else 0)
        return _clamp01(Float32(step_i) / Float32(n))
    if spec.family == EASE_FAM_IRREGULAR:
        var n = max(2, Int(spec.p0))
        var rand = _clamp01(spec.p1)
        var seed = Int(spec.p2)
        if t <= Float32(0.0):
            return Float32(0.0)
        if t >= Float32(1.0):
            return Float32(1.0)
        var seg_f = t * Float32(n)
        var i0 = min(n - 1, Int(floor(seg_f)))
        var i1 = i0 + 1
        var frac = seg_f - Float32(i0)
        var y0 = Float32(0.0) if i0 == 0 else _clamp01(Float32(i0) / Float32(n) + (_irreg_hash(i0, seed) - Float32(0.5)) * (rand / Float32(n)))
        var y1 = Float32(1.0) if i1 >= n else _clamp01(Float32(i1) / Float32(n) + (_irreg_hash(i1, seed) - Float32(0.5)) * (rand / Float32(n)))
        return y0 + (y1 - y0) * frac

    if spec.direction == EASE_DIR_IN:
        return _eval_in_core(spec.family, t, spec.p0, spec.p1)
    if spec.direction == EASE_DIR_OUT:
        return Float32(1.0) - _eval_in_core(spec.family, Float32(1.0) - t, spec.p0, spec.p1)
    if spec.direction == EASE_DIR_IN_OUT:
        if t < Float32(0.5):
            return Float32(0.5) * _eval_in_core(spec.family, t * Float32(2.0), spec.p0, spec.p1)
        return Float32(0.5) + Float32(0.5) * (Float32(1.0) - _eval_in_core(spec.family, Float32(2.0) - t * Float32(2.0), spec.p0, spec.p1))
    # EASE_DIR_OUT_IN
    if t < Float32(0.5):
        return Float32(0.5) * (Float32(1.0) - _eval_in_core(spec.family, Float32(1.0) - t * Float32(2.0), spec.p0, spec.p1))
    return Float32(0.5) + Float32(0.5) * _eval_in_core(spec.family, t * Float32(2.0) - Float32(1.0), spec.p0, spec.p1)


def parse_ease(expr_in: String) -> EaseSpec:
    """Parses Anime v4 easing names and parameterized expressions (`outElastic`, `cubicBezier(...)`, `spring(...)`, `steps(6)`)."""
    var s = String(expr_in.strip())
    var low = s.lower()
    if low.byte_length() == 0 or low == "linear" or low == "none":
        return EaseSpec(EASE_FAM_LINEAR, EASE_DIR_OUT)

    # Extract optional parenthesized parameter list
    var lp = low.find("(").or_else(-1)
    var rp = low.find(")").or_else(-1)
    var head = String(low[byte=0:lp]) if lp >= 0 else low
    var params = _split_csv(String(low[byte=lp + 1 : rp])) if (lp >= 0 and rp > lp) else List[String]()

    if head == "cubicbezier" or head == "cubic-bezier" or head == "bezier":
        var x1 = _parse_f32_token(params[0], Float32(0.25)) if len(params) > 0 else Float32(0.25)
        var y1 = _parse_f32_token(params[1], Float32(0.1)) if len(params) > 1 else Float32(0.1)
        var x2 = _parse_f32_token(params[2], Float32(0.25)) if len(params) > 2 else Float32(0.25)
        var y2 = _parse_f32_token(params[3], Float32(1.0)) if len(params) > 3 else Float32(1.0)
        return EaseSpec.cubic_bezier(x1, y1, x2, y2)

    if head == "spring":
        if len(params) == 2:
            return EaseSpec.from_spring(SpringSpec.perceptual(_parse_f32_token(params[0], Float32(0.6)), _parse_f32_token(params[1], Float32(0.25))))
        var m = _parse_f32_token(params[0], Float32(1.0)) if len(params) > 0 else Float32(1.0)
        var k = _parse_f32_token(params[1], Float32(100.0)) if len(params) > 1 else Float32(100.0)
        var c = _parse_f32_token(params[2], Float32(10.0)) if len(params) > 2 else Float32(10.0)
        var v = _parse_f32_token(params[3], Float32(0.0)) if len(params) > 3 else Float32(0.0)
        return EaseSpec.from_spring(SpringSpec(m, k, c, v))

    if head == "steps":
        var n = Int(_parse_f32_token(params[0], Float32(5.0))) if len(params) > 0 else 5
        var fs = (params[1] == "true" or params[1] == "1" or params[1] == "start") if len(params) > 1 else False
        return EaseSpec.steps(n, fs)

    if head == "irregular":
        var n = Int(_parse_f32_token(params[0], Float32(10.0))) if len(params) > 0 else 10
        var r = _parse_f32_token(params[1], Float32(1.0)) if len(params) > 1 else Float32(1.0)
        return EaseSpec.irregular(n, r, 42)

    var dir = EASE_DIR_OUT
    var fam_s = head
    if head.startswith("inout"):
        dir = EASE_DIR_IN_OUT
        fam_s = String(head[byte=5:])
    elif head.startswith("outin"):
        dir = EASE_DIR_OUT_IN
        fam_s = String(head[byte=5:])
    elif head.startswith("in"):
        dir = EASE_DIR_IN
        fam_s = String(head[byte=2:])
    elif head.startswith("out"):
        dir = EASE_DIR_OUT
        fam_s = String(head[byte=3:])

    var fam = EASE_FAM_QUAD
    if fam_s == "quad":
        fam = EASE_FAM_QUAD
    elif fam_s == "cubic":
        fam = EASE_FAM_CUBIC
    elif fam_s == "quart":
        fam = EASE_FAM_QUART
    elif fam_s == "quint":
        fam = EASE_FAM_QUINT
    elif fam_s == "sine":
        fam = EASE_FAM_SINE
    elif fam_s == "expo":
        fam = EASE_FAM_EXPO
    elif fam_s == "circ":
        fam = EASE_FAM_CIRC
    elif fam_s == "back":
        fam = EASE_FAM_BACK
    elif fam_s == "elastic":
        fam = EASE_FAM_ELASTIC
    elif fam_s == "bounce":
        fam = EASE_FAM_BOUNCE
    elif fam_s == "linear":
        fam = EASE_FAM_LINEAR

    var p0 = _parse_f32_token(params[0], Float32(0.0)) if len(params) > 0 else Float32(0.0)
    var p1 = _parse_f32_token(params[1], Float32(0.0)) if len(params) > 1 else Float32(0.0)
    return EaseSpec(fam, dir, p0, p1)


def ease_preset_names() -> List[String]:
    var out = List[String]()
    out.append("linear")
    out.append("inOutQuad")
    out.append("outCubic")
    out.append("inOutCubic")
    out.append("outExpo")
    out.append("inOutCirc")
    out.append("outBack")
    out.append("outElastic")
    out.append("outBounce")
    out.append("cubicBezier(0.22,1,0.36,1)")
    out.append("spring(0.6,0.3)")
    out.append("steps(6)")
    return out^


# ---------------------------------------------------------------------------
# 3. 1D & 2D Grid Stagger Engine
# ---------------------------------------------------------------------------


struct StaggerConfig(Copyable, ImplicitlyCopyable, Movable):
    var step: Float32
    var start: Float32
    var from_mode: Int
    var from_index: Int
    var grid_cols: Int
    var grid_rows: Int
    var axis: Int
    var ease: EaseSpec
    var use_range: Bool
    var range_min: Float32
    var range_max: Float32

    def __init__(
        out self,
        step: Float32 = Float32(0.08),
        start: Float32 = Float32(0.0),
        from_mode: Int = STAGGER_FROM_FIRST,
        from_index: Int = 0,
        grid_cols: Int = 0,
        grid_rows: Int = 0,
        axis: Int = STAGGER_AXIS_BOTH,
        ease: EaseSpec = EaseSpec(EASE_FAM_LINEAR, EASE_DIR_OUT),
        use_range: Bool = False,
        range_min: Float32 = Float32(0.0),
        range_max: Float32 = Float32(1.0),
    ):
        self.step = step
        self.start = start
        self.from_mode = from_mode
        self.from_index = from_index
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.axis = axis
        self.ease = ease
        self.use_range = use_range
        self.range_min = range_min
        self.range_max = range_max


def compute_stagger(total: Int, cfg: StaggerConfig) -> List[Float32]:
    """Computes Anime v4 1D or 2D grid stagger values/delays across `total` targets."""
    var n = max(0, total)
    var out = List[Float32](capacity=n)
    if n == 0:
        return out^

    var is_grid = cfg.grid_cols > 0 and cfg.grid_rows > 0
    var dists = List[Float32](capacity=n)
    var max_d = Float32(0.0)

    if is_grid:
        var cols = cfg.grid_cols
        var rows = cfg.grid_rows
        var ox = Float32(0.0)
        var oy = Float32(0.0)
        if cfg.from_mode == STAGGER_FROM_LAST:
            ox = Float32(cols - 1)
            oy = Float32(rows - 1)
        elif cfg.from_mode == STAGGER_FROM_CENTER:
            ox = Float32(cols - 1) * Float32(0.5)
            oy = Float32(rows - 1) * Float32(0.5)
        elif cfg.from_mode == STAGGER_FROM_INDEX:
            var fi = max(0, min(n - 1, cfg.from_index))
            ox = Float32(fi % cols)
            oy = Float32(fi // cols)

        for i in range(n):
            var cx = Float32(i % cols)
            var cy = Float32(i // cols)
            var dx = abs(cx - ox)
            var dy = abs(cy - oy)
            var d = dx if cfg.axis == STAGGER_AXIS_X else (dy if cfg.axis == STAGGER_AXIS_Y else sqrt(dx * dx + dy * dy))
            dists.append(d)
            if d > max_d:
                max_d = d
    else:
        var origin = Float32(0.0)
        if cfg.from_mode == STAGGER_FROM_LAST:
            origin = Float32(n - 1)
        elif cfg.from_mode == STAGGER_FROM_CENTER:
            origin = Float32(n - 1) * Float32(0.5)
        elif cfg.from_mode == STAGGER_FROM_INDEX:
            origin = Float32(max(0, min(n - 1, cfg.from_index)))
        for i in range(n):
            var d = abs(Float32(i) - origin)
            dists.append(d)
            if d > max_d:
                max_d = d

    for i in range(n):
        var norm = (dists[i] / max_d) if max_d > Float32(1e-6) else Float32(0.0)
        var eased = eval_ease(cfg.ease, norm)
        if cfg.use_range:
            out.append(cfg.start + cfg.range_min + (cfg.range_max - cfg.range_min) * eased)
        else:
            out.append(cfg.start + eased * max_d * cfg.step)
    return out^


# ---------------------------------------------------------------------------
# 4. Composable Multi-Track Timeline (`AnimeTimeline`)
# ---------------------------------------------------------------------------


struct AnimeTrack(Copyable, Movable):
    var target_id: String
    var property: String
    var start_s: Float32
    var duration_s: Float32
    var from_val: Float32
    var to_val: Float32
    var ease: EaseSpec
    var loop_count: Int         # 1 = play once, >1 = repeat N times, -1 = infinite
    var alternate: Bool         # yoyo ping-pong on odd iterations
    var composition: Int        # COMP_REPLACE or COMP_ADDITIVE

    def __init__(
        out self,
        target_id: String = "obj",
        property: String = "x",
        start_s: Float32 = Float32(0.0),
        duration_s: Float32 = Float32(0.5),
        from_val: Float32 = Float32(0.0),
        to_val: Float32 = Float32(1.0),
        ease: EaseSpec = EaseSpec(EASE_FAM_CUBIC, EASE_DIR_OUT),
        loop_count: Int = 1,
        alternate: Bool = False,
        composition: Int = COMP_REPLACE,
    ):
        self.target_id = target_id
        self.property = property
        self.start_s = max(Float32(0.0), start_s)
        self.duration_s = max(Float32(1e-4), duration_s)
        self.from_val = from_val
        self.to_val = to_val
        self.ease = ease
        self.loop_count = loop_count
        self.alternate = alternate
        self.composition = composition

    def __init__(out self, *, copy: Self):
        self.target_id = copy.target_id
        self.property = copy.property
        self.start_s = copy.start_s
        self.duration_s = copy.duration_s
        self.from_val = copy.from_val
        self.to_val = copy.to_val
        self.ease = copy.ease
        self.loop_count = copy.loop_count
        self.alternate = copy.alternate
        self.composition = copy.composition

    def end_s(self) -> Float32:
        var reps = max(1, self.loop_count) if self.loop_count > 0 else 1
        return self.start_s + self.duration_s * Float32(reps)

    def eval_progress(self, time_s: Float32) -> Tuple[Bool, Float32]:
        """Returns `(started, eased_progress)` at timeline time `time_s`."""
        if time_s < self.start_s:
            return (False, Float32(0.0))
        var local_t = time_s - self.start_s
        var iter_f = local_t / self.duration_s
        var iter_idx = Int(floor(iter_f))
        var raw_p = iter_f - Float32(iter_idx)
        if self.loop_count > 0 and iter_idx >= self.loop_count:
            var last_odd = self.alternate and ((self.loop_count - 1) % 2 == 1)
            return (True, eval_ease(self.ease, Float32(0.0) if last_odd else Float32(1.0)))
        if self.alternate and (iter_idx % 2 == 1):
            raw_p = Float32(1.0) - raw_p
        return (True, eval_ease(self.ease, _clamp01(raw_p)))


struct AnimeTimeline(Copyable, Movable):
    """Multi-track Anime v4 timeline with labels, relative positions (`+=`, `-=`, `<<`, `<`), and replace/additive composition."""

    var name: String
    var playback_rate: Float32
    var tracks: List[AnimeTrack]
    var labels: Dict[String, Float32]
    var last_start_s: Float32
    var last_end_s: Float32

    def __init__(out self, name: String = "timeline"):
        self.name = name
        self.playback_rate = Float32(1.0)
        self.tracks = List[AnimeTrack]()
        self.labels = Dict[String, Float32]()
        self.last_start_s = Float32(0.0)
        self.last_end_s = Float32(0.0)

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.playback_rate = copy.playback_rate
        self.tracks = List[AnimeTrack]()
        for i in range(len(copy.tracks)):
            self.tracks.append(copy.tracks[i].copy())
        self.labels = Dict[String, Float32]()
        for entry in copy.labels.items():
            self.labels[entry.key] = entry.value
        self.last_start_s = copy.last_start_s
        self.last_end_s = copy.last_end_s

    def duration_s(self) -> Float32:
        var d = Float32(0.0)
        for i in range(len(self.tracks)):
            d = max(d, self.tracks[i].end_s())
        return d

    def add_label(mut self, label: String, time_s: Float32 = Float32(-1.0)):
        self.labels[label] = time_s if time_s >= Float32(0.0) else self.last_end_s

    def resolve_position(self, pos_expr: String) -> Float32:
        """Resolves Anime v4 relative position expressions (`""`, `"+=0.2"`, `"-=0.1"`, `"<<"`, `"<"`, `"label+=0.2"`)."""
        var s = String(pos_expr.strip())
        if s.byte_length() == 0:
            return self.last_end_s
        if s == "<<" or s == "<":
            return self.last_start_s
        if s.startswith("+="):
            return max(Float32(0.0), self.last_end_s + _parse_f32_token(String(s[byte=2:]), Float32(0.0)))
        if s.startswith("-="):
            return max(Float32(0.0), self.last_end_s - _parse_f32_token(String(s[byte=2:]), Float32(0.0)))
        if s.startswith("<<+="):
            return max(Float32(0.0), self.last_start_s + _parse_f32_token(String(s[byte=4:]), Float32(0.0)))
        if s.startswith("<<-="):
            return max(Float32(0.0), self.last_start_s - _parse_f32_token(String(s[byte=4:]), Float32(0.0)))
        # Check `label+=offset` / `label-=offset` / `label`
        var plus = s.find("+=").or_else(-1)
        if plus > 0:
            var lname = String(String(s[byte=0:plus]).strip())
            var off = _parse_f32_token(String(s[byte=plus + 2:]), Float32(0.0))
            if lname in self.labels:
                try:
                    return max(Float32(0.0), self.labels[lname] + off)
                except:
                    pass
        var minus = s.find("-=").or_else(-1)
        if minus > 0:
            var lname = String(String(s[byte=0:minus]).strip())
            var off = _parse_f32_token(String(s[byte=minus + 2:]), Float32(0.0))
            if lname in self.labels:
                try:
                    return max(Float32(0.0), self.labels[lname] - off)
                except:
                    pass
        if s in self.labels:
            try:
                return self.labels[s]
            except:
                pass
        return max(Float32(0.0), _parse_f32_token(s, self.last_end_s))

    def add(
        mut self,
        target_id: String,
        property: String,
        from_val: Float32,
        to_val: Float32,
        duration_s: Float32,
        ease: EaseSpec = EaseSpec(EASE_FAM_CUBIC, EASE_DIR_OUT),
        position: String = "",
        loop_count: Int = 1,
        alternate: Bool = False,
        composition: Int = COMP_REPLACE,
    ):
        var st = self.resolve_position(position)
        var tr = AnimeTrack(target_id, property, st, duration_s, from_val, to_val, ease, loop_count, alternate, composition)
        self.last_start_s = st
        self.last_end_s = max(self.last_end_s, tr.end_s())
        self.tracks.append(tr^)

    def eval_property(
        self,
        target_id: String,
        property: String,
        time_s: Float32,
        base_value: Float32 = Float32(0.0),
    ) -> Float32:
        """Evaluates `(target_id, property)` at `time_s` honoring `COMP_REPLACE` and `COMP_ADDITIVE` tracks."""
        var t = max(Float32(0.0), time_s * self.playback_rate)
        var val = base_value
        var add_delta = Float32(0.0)
        for i in range(len(self.tracks)):
            ref tr = self.tracks[i]
            if tr.target_id != target_id or tr.property != property:
                continue
            var ev = tr.eval_progress(t)
            if not ev[0]:
                continue
            var cur = tr.from_val + (tr.to_val - tr.from_val) * ev[1]
            if tr.composition == COMP_ADDITIVE:
                add_delta += cur - tr.from_val
            else:
                val = cur
        return val + add_delta


# ---------------------------------------------------------------------------
# 5. FLIP Auto-Layout Animator & Physics Inertia Draggable
# ---------------------------------------------------------------------------


@fieldwise_init
struct FlipRect(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32


@fieldwise_init
struct _FlipEntry(Copyable, ImplicitlyCopyable, Movable):
    var from_rect: FlipRect
    var to_rect: FlipRect
    var start_s: Float32
    var duration_s: Float32
    var ease: EaseSpec


struct FlipLayoutAnimator(Copyable, Movable):
    """Anime v4 / FLIP layout delta animator (`record_before` -> layout change -> `commit_after` -> `eval_rect`)."""

    var snapshots: Dict[String, FlipRect]
    var active: Dict[String, _FlipEntry]
    var reduced_motion: Bool

    def __init__(out self, reduced_motion: Bool = False):
        self.snapshots = Dict[String, FlipRect]()
        self.active = Dict[String, _FlipEntry]()
        self.reduced_motion = reduced_motion

    def __init__(out self, *, copy: Self):
        self.snapshots = Dict[String, FlipRect]()
        for e in copy.snapshots.items():
            self.snapshots[e.key] = e.value
        self.active = Dict[String, _FlipEntry]()
        for e in copy.active.items():
            self.active[e.key] = e.value
        self.reduced_motion = copy.reduced_motion

    def record_before(mut self, widget_id: String, rect: FlipRect):
        self.snapshots[widget_id] = rect

    def commit_after(
        mut self,
        widget_id: String,
        new_rect: FlipRect,
        now_s: Float32,
        duration_s: Float32 = Float32(0.32),
        ease: EaseSpec = EaseSpec.from_spring(SpringSpec.perceptual(Float32(0.42), Float32(0.18))),
    ):
        var prev = new_rect
        if widget_id in self.snapshots:
            try:
                prev = self.snapshots[widget_id]
            except:
                pass
        var dur = Float32(0.001) if self.reduced_motion else max(Float32(0.01), duration_s)
        self.active[widget_id] = _FlipEntry(prev, new_rect, now_s, dur, ease)

    def eval_rect(self, widget_id: String, now_s: Float32, fallback: FlipRect) -> FlipRect:
        if widget_id not in self.active:
            return fallback
        try:
            var e = self.active[widget_id]
            var p = eval_ease(e.ease, _clamp01((now_s - e.start_s) / e.duration_s))
            return FlipRect(
                e.from_rect.x + (e.to_rect.x - e.from_rect.x) * p,
                e.from_rect.y + (e.to_rect.y - e.from_rect.y) * p,
                e.from_rect.w + (e.to_rect.w - e.from_rect.w) * p,
                e.from_rect.h + (e.to_rect.h - e.from_rect.h) * p,
            )
        except:
            return fallback


struct InertiaDraggable(Copyable, ImplicitlyCopyable, Movable):
    """Bounded 2D physics draggable with rubber-band overscroll, release flick inertia, and grid snapping."""

    var pos: Vec2
    var vel: Vec2
    var min_bounds: Vec2
    var max_bounds: Vec2
    var elasticity: Float32
    var friction: Float32
    var snap_step: Vec2
    var dragging: Bool

    def __init__(
        out self,
        pos: Vec2 = Vec2(),
        min_bounds: Vec2 = Vec2(-100.0, -100.0),
        max_bounds: Vec2 = Vec2(100.0, 100.0),
        elasticity: Float32 = Float32(0.35),
        friction: Float32 = Float32(6.0),
        snap_step: Vec2 = Vec2(),
    ):
        self.pos = pos
        self.vel = Vec2()
        self.min_bounds = min_bounds
        self.max_bounds = max_bounds
        self.elasticity = _clamp01(elasticity)
        self.friction = max(Float32(0.5), friction)
        self.snap_step = snap_step
        self.dragging = False

    def drag_to(mut self, raw_pos: Vec2, dt: Float32):
        self.dragging = True
        var rx = raw_pos.x
        var ry = raw_pos.y
        if rx < self.min_bounds.x:
            rx = self.min_bounds.x + (rx - self.min_bounds.x) * self.elasticity
        elif rx > self.max_bounds.x:
            rx = self.max_bounds.x + (rx - self.max_bounds.x) * self.elasticity
        if ry < self.min_bounds.y:
            ry = self.min_bounds.y + (ry - self.min_bounds.y) * self.elasticity
        elif ry > self.max_bounds.y:
            ry = self.max_bounds.y + (ry - self.max_bounds.y) * self.elasticity
        var next_p = Vec2(rx, ry)
        if dt > Float32(1e-5):
            self.vel = (next_p - self.pos) * (Float32(1.0) / dt)
        self.pos = next_p

    def release(mut self):
        self.dragging = False

    def step(mut self, dt: Float32):
        if self.dragging or dt <= Float32(0.0):
            return
        self.pos = self.pos + self.vel * dt
        var decay = exp(-self.friction * dt)
        self.vel = self.vel * decay
        # Clamp/spring back inside bounds
        var tx = max(self.min_bounds.x, min(self.max_bounds.x, self.pos.x))
        var ty = max(self.min_bounds.y, min(self.max_bounds.y, self.pos.y))
        if self.snap_step.x > Float32(1e-4) and abs(self.vel.x) < Float32(20.0):
            tx = floor(tx / self.snap_step.x + Float32(0.5)) * self.snap_step.x
            tx = max(self.min_bounds.x, min(self.max_bounds.x, tx))
        if self.snap_step.y > Float32(1e-4) and abs(self.vel.y) < Float32(20.0):
            ty = floor(ty / self.snap_step.y + Float32(0.5)) * self.snap_step.y
            ty = max(self.min_bounds.y, min(self.max_bounds.y, ty))
        var pull = Float32(1.0) - exp(-Float32(14.0) * dt)
        self.pos = Vec2(self.pos.x + (tx - self.pos.x) * pull, self.pos.y + (ty - self.pos.y) * pull)


# ---------------------------------------------------------------------------
# 6. Arc-Length Motion Path, Polyline Morphing & Drawable Stroke Range
# ---------------------------------------------------------------------------


struct MotionPath2D(Copyable, Movable):
    var points: List[Vec2]
    var cum_lengths: List[Float32]
    var total_length: Float32

    def __init__(out self, points: List[Vec2]):
        self.points = points.copy()
        self.cum_lengths = List[Float32](capacity=len(points))
        self.total_length = Float32(0.0)
        if len(points) > 0:
            self.cum_lengths.append(Float32(0.0))
            for i in range(1, len(points)):
                self.total_length += (points[i] - points[i - 1]).length()
                self.cum_lengths.append(self.total_length)

    def __init__(out self, *, copy: Self):
        self.points = copy.points.copy()
        self.cum_lengths = copy.cum_lengths.copy()
        self.total_length = copy.total_length

    def sample(self, t_in: Float32) -> Tuple[Vec2, Float32]:
        """Samples constant-speed `(position, tangent_angle_rad)` at normalized arc-length `t_in`."""
        var n = len(self.points)
        if n == 0:
            return (Vec2(), Float32(0.0))
        if n == 1 or self.total_length <= Float32(1e-6):
            return (self.points[0], Float32(0.0))
        var target_d = _clamp01(t_in) * self.total_length
        for i in range(n - 1):
            var d0 = self.cum_lengths[i]
            var d1 = self.cum_lengths[i + 1]
            if target_d <= d1 or i == n - 2:
                var seg = max(Float32(1e-6), d1 - d0)
                var f = _clamp01((target_d - d0) / seg)
                var p = self.points[i] + (self.points[i + 1] - self.points[i]) * f
                var dv = self.points[i + 1] - self.points[i]
                var ang = atan2(dv.y, dv.x)
                return (p, ang)
        return (self.points[n - 1], Float32(0.0))


def resample_polyline(points: List[Vec2], sample_count: Int) -> List[Vec2]:
    var path = MotionPath2D(points)
    var k = max(2, sample_count)
    var out = List[Vec2](capacity=k)
    for i in range(k):
        var t = Float32(i) / Float32(k - 1)
        out.append(path.sample(t)[0])
    return out^


def morph_polyline(a: List[Vec2], b: List[Vec2], t_in: Float32, sample_count: Int = 32) -> List[Vec2]:
    """Uniform-arclength polyline morph between arbitrary shapes `a` and `b` at progress `t_in`."""
    var ra = resample_polyline(a, sample_count)
    var rb = resample_polyline(b, sample_count)
    var t = _clamp01(t_in)
    var out = List[Vec2](capacity=len(ra))
    for i in range(len(ra)):
        out.append(ra[i] + (rb[i] - ra[i]) * t)
    return out^


def slice_drawable_path(points: List[Vec2], start_t: Float32, end_t: Float32, samples: Int = 32) -> List[Vec2]:
    """Slices a polyline to normalized `[start_t, end_t]` arc-length range for SVG/GPU stroke draw-on."""
    var s0 = _clamp01(min(start_t, end_t))
    var s1 = _clamp01(max(start_t, end_t))
    var out = List[Vec2]()
    if s1 - s0 <= Float32(1e-5) or len(points) < 2:
        return out^
    var path = MotionPath2D(points)
    var k = max(2, samples)
    for i in range(k):
        var t = s0 + (s1 - s0) * (Float32(i) / Float32(k - 1))
        out.append(path.sample(t)[0])
    return out^


def render_ease_svg(title: String, spec: EaseSpec, width: Int = 480, height: Int = 260) -> String:
    """Renders a clean publication-grade SVG plot of any `EaseSpec` curve (including spring overshoot!)."""
    var w = max(200, width)
    var h = max(140, height)
    var pad = Float32(36.0)
    var pw = Float32(w) - pad * Float32(2.0)
    var ph = Float32(h) - pad * Float32(2.4)
    var d_path = String("M ")
    var n = 64
    for i in range(n + 1):
        var t = Float32(i) / Float32(n)
        var y = eval_ease(spec, t)
        var sx = pad + t * pw
        var sy = pad + ph * Float32(0.85) - y * ph * Float32(0.70)
        if i > 0:
            d_path += " L "
        d_path += _fmt_f2(sx) + " " + _fmt_f2(sy)
    var svg = String('<?xml version="1.0" encoding="UTF-8"?>\n')
    svg += '<svg xmlns="http://www.w3.org/2000/svg" width="' + String(w) + '" height="' + String(h) + '" viewBox="0 0 ' + String(w) + ' ' + String(h) + '">\n'
    svg += '  <rect width="100%" height="100%" fill="#0F1117"/>\n'
    var y0 = pad + ph * Float32(0.85)
    var y1 = pad + ph * Float32(0.15)
    svg += '  <line x1="' + _fmt_f2(pad) + '" y1="' + _fmt_f2(y0) + '" x2="' + _fmt_f2(pad + pw) + '" y2="' + _fmt_f2(y0) + '" stroke="#2B3140" stroke-width="1"/>\n'
    svg += '  <line x1="' + _fmt_f2(pad) + '" y1="' + _fmt_f2(y1) + '" x2="' + _fmt_f2(pad + pw) + '" y2="' + _fmt_f2(y1) + '" stroke="#2B3140" stroke-dasharray="4,3" stroke-width="1"/>\n'
    svg += '  <path d="' + d_path + '" fill="none" stroke="#FF6B4A" stroke-width="2.4" stroke-linecap="round"/>\n'
    svg += '  <text x="' + _fmt_f2(pad) + '" y="' + String(h - 14) + '" font-family="monospace" font-size="12" fill="#E5E7EB">' + title + "</text>\n"
    svg += "</svg>\n"
    return svg^


# ---------------------------------------------------------------------------
# 7. Persistent Studio Resource (`MotionStudioSession`)
# ---------------------------------------------------------------------------


struct MotionStudioSession(Resource, Copyable, Movable):
    """Live Anime v4 motion timeline state stored as a Flint ECS/Studio `Resource`."""

    comptime RESOURCE_ID: UInt64 = UInt64(0x4D4F5449_4F4E3031)

    var timeline: AnimeTimeline
    var revision: Int

    def __init__(out self):
        self.timeline = AnimeTimeline("studio_motion")
        self.revision = 0

    def __init__(out self, *, copy: Self):
        self.timeline = copy.timeline.copy()
        self.revision = copy.revision
