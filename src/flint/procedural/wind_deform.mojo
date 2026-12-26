"""Exact-Jacobian Procedural Wind Deformation & Flow Field (`flint.procedural.wind_deform`).

100% Pure Mojo 1.2 adaptation of `common/wind.glsl` from *gokayfem/glsl-studies* (MIT License):
  - `WindBasis`: orthonormal local frame `(x, bend_dir, axis)` with zero-allocation forward/transpose transforms.
  - `WindField`: scene-wide coherent gust & eddy velocity field (`wind_velocity`, `wind_advect`).
  - `wind_spring_harmonic`, `wind_response`, `wind_sample`, `wind_instance_sample`: damped 4-harmonic
    spring-recoil gust response (`sin(phase/2)^8`) with deterministic per-instance trait hashing.
  - `wind_deform`, `wind_rest_point` (exact analytical inverse `< 2e-6`), and `wind_deform_normal`
    (exact inverse-transpose Jacobian for smooth shading under combined bend + twist).
  - `wind_padding_radius` & `wind_march_scale`: exact conservative AABB padding and sphere-trace
    Lipschitz step scaling for raymarching wind-deformed SDFs.
  - `emit_wind_glsl_es300()` & `emit_wind_wgsl()`: drop-in shader source emitters matching CPU math.
"""
from std.math import abs, cos, floor, max, min, sin, sqrt

from flint.core.math import Vec2, Vec3

comptime _TAU: Float32 = 6.28318530718


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _smoothstep(edge0: Float32, edge1: Float32, x: Float32) -> Float32:
    var denom = edge1 - edge0
    if abs(denom) < Float32(1e-12):
        return Float32(0.0) if x < edge0 else Float32(1.0)
    var t = _clamp01((x - edge0) / denom)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _glsl_mod(x: Float32, y: Float32) -> Float32:
    return x - y * floor(x / y)


@fieldwise_init
struct WindBasis(Copyable, ImplicitlyCopyable, Movable):
    """Orthonormal 3x3 basis with columns `(c0=local_x, c1=bend_dir, c2=axis)`."""
    var c0: Vec3
    var c1: Vec3
    var c2: Vec3

    @always_inline
    def mul(self, v: Vec3) -> Vec3:
        """Applies `frame * v` (local to world/object)."""
        return self.c0 * v.x + self.c1 * v.y + self.c2 * v.z

    @always_inline
    def transpose_mul(self, v: Vec3) -> Vec3:
        """Applies `transpose(frame) * v` (world/object to local)."""
        return Vec3(self.c0.dot(v), self.c1.dot(v), self.c2.dot(v))


@fieldwise_init
struct WindField(Copyable, ImplicitlyCopyable, Movable):
    """Scene-wide coherent wind velocity field in world units/sec."""
    var mean_velocity: Vec3
    var up: Vec3
    var period: Float32
    var wavelength: Float32
    var gustiness: Float32
    var eddies: Float32

    @staticmethod
    def default() -> Self:
        return Self(
            mean_velocity=Vec3(4.0, 0.0, 1.0),
            up=Vec3(0.0, 1.0, 0.0),
            period=Float32(5.0),
            wavelength=Float32(12.0),
            gustiness=Float32(0.65),
            eddies=Float32(0.35),
        )


@always_inline
def wind_spring_harmonic(phase: Float32, n: Float32) -> Float32:
    """Steady periodic response of a damped spring (`zeta=0.24`, `fn=3.35`) to `cos(n*phase)`."""
    var ratio = n / Float32(3.35)
    var real_part = Float32(1.0) - ratio * ratio
    var loss = Float32(2.0) * Float32(0.24) * ratio
    return (real_part * cos(n * phase) + loss * sin(n * phase)) / (
        real_part * real_part + loss * loss
    )


def wind_response(
    seconds: Float32, period: Float32, intensity: Float32, flutter_phase: Float32
) -> Vec3:
    """Returns `(bend, axial_roll_rad, edge_flex)` for a damped stalk under periodic `sin^8` gusts."""
    var strength = _clamp01(intensity)
    if strength == Float32(0.0) or period <= Float32(0.0):
        return Vec3()
    var phase = _TAU * (_glsl_mod(seconds, period) / period)
    var gust = Float32(0.5) - Float32(0.5) * cos(phase)
    gust = gust * gust
    gust = gust * gust
    var bend = (
        Float32(35.0)
        - Float32(56.0) * wind_spring_harmonic(phase, Float32(1.0))
        + Float32(28.0) * wind_spring_harmonic(phase, Float32(2.0))
        - Float32(8.0) * wind_spring_harmonic(phase, Float32(3.0))
        + wind_spring_harmonic(phase, Float32(4.0))
    ) / Float32(128.0)
    var load = strength * gust
    var flutter = _smoothstep(Float32(0.18), Float32(0.76), load)
    return Vec3(
        strength * bend,
        Float32(0.16) * load + Float32(0.43) * flutter * sin(Float32(8.0) * phase + flutter_phase - Float32(0.55)),
        flutter * sin(Float32(8.0) * phase + flutter_phase - Float32(1.18)),
    )


def wind_sample(seconds: Float32, period: Float32, intensity: Float32) -> Vec3:
    return wind_response(seconds, period, intensity, Float32(0.0))


@always_inline
def wind_trait(persistent_id: UInt32, stream: UInt32) -> Float32:
    """Deterministic `[0, 1)` variate keyed by persistent instance ID and stream index."""
    var x = persistent_id * UInt32(747796405) + stream * UInt32(2891336453) + UInt32(1)
    x ^= x >> UInt32(16)
    x *= UInt32(2246822519)
    x ^= x >> UInt32(13)
    x *= UInt32(3266489917)
    x ^= x >> UInt32(16)
    return Float32(x >> UInt32(8)) / Float32(16777216.0)


def wind_instance_sample(
    seconds: Float32,
    period: Float32,
    intensity: Float32,
    rest_anchor_world: Vec3,
    wave_vector: Vec3,
    persistent_id: UInt32,
) -> Vec3:
    """Spatially coherent gust response across instanced foliage/banners with per-instance lag."""
    if period <= Float32(0.0) or intensity <= Float32(0.0):
        return Vec3()
    var cycles = _glsl_mod(seconds, Float32(3.0) * period) / period - rest_anchor_world.dot(wave_vector)
    var envelope = Float32(0.84) + Float32(0.16) * cos(Float32(2.09439510239) * cycles)
    var lag = Float32(0.035) * (wind_trait(persistent_id, UInt32(0)) - Float32(0.5))
    var flutter_phase = _TAU * wind_trait(persistent_id, UInt32(1))
    var resp = wind_response(
        (cycles - lag) * period,
        period,
        _clamp01(intensity) * envelope,
        flutter_phase,
    )
    var sx = Float32(0.82) + Float32(0.36) * wind_trait(persistent_id, UInt32(2))
    var syz = Float32(0.75) + Float32(0.50) * wind_trait(persistent_id, UInt32(3))
    return Vec3(resp.x * sx, resp.y * syz, resp.z * syz)


def wind_frame(axis: Vec3, direction: Vec3) -> WindBasis:
    """Builds an orthonormal basis with `c2` along `axis` (anchor->tip) and `c1` along transverse bend."""
    var axis_len = axis.length()
    var z = axis * (Float32(1.0) / axis_len) if axis_len > Float32(0.0) else Vec3(0.0, 0.0, 1.0)
    var y = direction - z * direction.dot(z)
    if y.dot(y) <= Float32(1e-10) * direction.dot(direction):
        var ref_v = Vec3(0.0, 1.0, 0.0) if abs(z.y) < Float32(0.9) else Vec3(1.0, 0.0, 0.0)
        y = ref_v - z * ref_v.dot(z)
    var y_len = y.length()
    y = y * (Float32(1.0) / y_len) if y_len > Float32(1e-12) else Vec3(0.0, 1.0, 0.0)
    var x = y.cross(z)
    return WindBasis(x, y, z)


def wind_velocity(field: WindField, world_point: Vec3, seconds: Float32) -> Vec3:
    """Evaluates coherent world-space wind velocity with advancing gust fronts and lateral eddies."""
    var speed = field.mean_velocity.length()
    if (
        speed == Float32(0.0)
        or field.period <= Float32(0.0)
        or field.wavelength <= Float32(0.0)
        or (field.gustiness <= Float32(0.0) and field.eddies <= Float32(0.0))
    ):
        return field.mean_velocity
    var basis = wind_frame(field.mean_velocity, field.up)
    var pos = basis.transpose_mul(world_point) * (Float32(1.0) / field.wavelength)
    var time = _glsl_mod(seconds, Float32(3.0) * field.period) / field.period
    var front = _TAU * (time - pos.z)
    var crest = Float32(0.5) - Float32(0.5) * cos(front)
    crest = crest * crest
    crest = crest * crest
    var along = Float32(1.0) + _clamp01(field.gustiness) * (crest - Float32(35.0 / 128.0))
    var lateral = (
        Float32(0.32) * sin(front / Float32(3.0) + _TAU * Float32(0.45) * pos.y)
        + Float32(0.13) * sin(Float32(2.0) * front + _TAU * Float32(1.7) * pos.y)
    )
    var lift = (
        Float32(0.12) * sin(Float32(2.0) * front / Float32(3.0) + _TAU * Float32(0.8) * pos.x)
        + Float32(0.05) * sin(Float32(3.0) * front - _TAU * Float32(1.4) * pos.x)
    )
    return (
        field.mean_velocity * along
        + (basis.c0 * lateral + basis.c1 * lift) * (speed * _clamp01(field.eddies))
    )


def wind_advect(field: WindField, point: Vec3, seconds: Float32, dt: Float32) -> Vec3:
    """Midpoint RK2 integration of a passive tracer (`dt < 0` backtraces a density sample)."""
    var mid = point + wind_velocity(field, point, seconds) * (Float32(0.5) * dt)
    return point + wind_velocity(field, mid, seconds + Float32(0.5) * dt) * dt


def wind_transverse_load(frame: WindBasis, direction: Vec3) -> Float32:
    """Fraction of wind flow transverse to the attachment axis (`c2`), in `[0, 1]`."""
    var speed = direction.length()
    if speed == Float32(0.0):
        return Float32(0.0)
    return min(Float32(1.0), frame.c2.cross(direction * (Float32(1.0) / speed)).length())


@always_inline
def wind_section(station: Float32, span: Float32, pose: Vec2) -> Vec2:
    """Smoothstep-profiled `(displacement, twist_rad)` at axial station `z in [0, span]`."""
    if span <= Float32(0.0):
        return Vec2()
    var s = _smoothstep(Float32(0.0), span, station)
    return Vec2(pose.x * s, pose.y * s)


@always_inline
def wind_rotate2(p: Vec2, angle: Float32) -> Vec2:
    var c = cos(angle)
    var s = sin(angle)
    return Vec2(c * p.x - s * p.y, s * p.x + c * p.y)


def wind_deform(
    point: Vec3, anchor: Vec3, frame: WindBasis, span: Float32, pose: Vec2
) -> Vec3:
    """Forward bend+twist deformation. Points at or behind `anchor` (`p.z <= 0`) stay strictly fixed."""
    if span <= Float32(0.0) or (pose.x == Float32(0.0) and pose.y == Float32(0.0)):
        return point
    var p = frame.transpose_mul(point - anchor)
    if p.z <= Float32(0.0):
        return point
    var sec = wind_section(p.z, span, pose)
    var rxy = wind_rotate2(Vec2(p.x, p.y), sec.y)
    var q = Vec3(rxy.x, rxy.y + sec.x, p.z)
    return anchor + frame.mul(q)


def wind_rest_point(
    point: Vec3, anchor: Vec3, frame: WindBasis, span: Float32, pose: Vec2
) -> Vec3:
    """Exact analytical inverse of `wind_deform` (`wind_rest_point(wind_deform(p)) == p`)."""
    if span <= Float32(0.0) or (pose.x == Float32(0.0) and pose.y == Float32(0.0)):
        return point
    var p = frame.transpose_mul(point - anchor)
    if p.z <= Float32(0.0):
        return point
    var sec = wind_section(p.z, span, pose)
    var rxy = wind_rotate2(Vec2(p.x, p.y - sec.x), -sec.y)
    var q = Vec3(rxy.x, rxy.y, p.z)
    return anchor + frame.mul(q)


def wind_deform_normal(
    point: Vec3, normal: Vec3, anchor: Vec3, frame: WindBasis, span: Float32, pose: Vec2
) -> Vec3:
    """Applies the exact inverse-transpose Jacobian of `wind_deform` to a unit rest normal."""
    if span <= Float32(0.0) or (pose.x == Float32(0.0) and pose.y == Float32(0.0)):
        return normal
    var p = frame.transpose_mul(point - anchor)
    if p.z <= Float32(0.0):
        return normal
    var u = _clamp01(p.z / span)
    var slope = Float32(6.0) * u * (Float32(1.0) - u) / span
    var angle = wind_section(p.z, span, pose).y
    var radial = wind_rotate2(Vec2(p.x, p.y), angle)
    var shear = Vec2(
        slope * (pose.y * (-radial.y)),
        slope * (pose.y * radial.x + pose.x),
    )
    var n = frame.transpose_mul(normal)
    var nxy = wind_rotate2(Vec2(n.x, n.y), angle)
    var nz = n.z - (nxy.x * shear.x + nxy.y * shear.y)
    var out = frame.mul(Vec3(nxy.x, nxy.y, nz))
    var l = out.length()
    return out * (Float32(1.0) / l) if l > Float32(1e-12) else normal


@always_inline
def wind_padding_radius(radius: Float32, pose: Vec2) -> Float32:
    """Conservative isotropic AABB padding radius for deformed rest geometry."""
    return abs(pose.x) + max(Float32(0.0), radius) * min(Float32(2.0), abs(pose.y))


@always_inline
def wind_march_scale(query_radius: Float32, span: Float32, pose: Vec2) -> Float32:
    """Conservative sphere-trace Lipschitz step-scale factor in `(0, 1]` for wind-deformed SDFs."""
    if span <= Float32(0.0):
        return Float32(1.0)
    var shear = (Float32(1.5) / span) * (
        abs(pose.x) + abs(pose.y) * (max(Float32(0.0), query_radius) + abs(pose.x))
    )
    return Float32(2.0) / (sqrt(Float32(4.0) + shear * shear) + shear)


# ---------------------------------------------------------------------------
# Drop-in GLSL ES 3.00 & WGSL Emitters (WebGL2 / WebGPU parity)
# ---------------------------------------------------------------------------

def emit_wind_glsl_es300() -> String:
    """Returns a standalone GLSL ES 3.00 wind deformation block matching `flint.procedural.wind_deform`."""
    return (
        "// Flint Engine v5 Wind Deformation (GLSL ES 3.00, adapted from gokayfem/glsl-studies MIT)\n"
        "vec2 windSection(float station, float span, vec2 pose) {\n"
        "    return span > 0.0 ? pose * smoothstep(0.0, span, station) : vec2(0.0);\n"
        "}\n"
        "vec2 windRotate(vec2 p, float a) {\n"
        "    float c = cos(a), s = sin(a);\n"
        "    return vec2(c * p.x - s * p.y, s * p.x + c * p.y);\n"
        "}\n"
        "vec3 windDeform(vec3 pt, vec3 anchor, mat3 frame, float span, vec2 pose) {\n"
        "    if (span <= 0.0 || all(equal(pose, vec2(0.0)))) return pt;\n"
        "    vec3 p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) return pt;\n"
        "    vec2 sec = windSection(p.z, span, pose);\n"
        "    p.xy = windRotate(p.xy, sec.y) + vec2(0.0, sec.x);\n"
        "    return anchor + frame * p;\n"
        "}\n"
        "vec3 windRestPoint(vec3 pt, vec3 anchor, mat3 frame, float span, vec2 pose) {\n"
        "    if (span <= 0.0 || all(equal(pose, vec2(0.0)))) return pt;\n"
        "    vec3 p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) return pt;\n"
        "    vec2 sec = windSection(p.z, span, pose);\n"
        "    p.xy = windRotate(p.xy - vec2(0.0, sec.x), -sec.y);\n"
        "    return anchor + frame * p;\n"
        "}\n"
        "vec3 windDeformNormal(vec3 pt, vec3 nrm, vec3 anchor, mat3 frame, float span, vec2 pose) {\n"
        "    if (span <= 0.0 || all(equal(pose, vec2(0.0)))) return nrm;\n"
        "    vec3 p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) return nrm;\n"
        "    float u = clamp(p.z / span, 0.0, 1.0);\n"
        "    float slope = 6.0 * u * (1.0 - u) / span;\n"
        "    float ang = windSection(p.z, span, pose).y;\n"
        "    vec2 rad = windRotate(p.xy, ang);\n"
        "    vec2 shear = slope * (pose.y * vec2(-rad.y, rad.x) + vec2(0.0, pose.x));\n"
        "    vec3 n = transpose(frame) * nrm;\n"
        "    n.xy = windRotate(n.xy, ang);\n"
        "    n.z -= dot(n.xy, shear);\n"
        "    return normalize(frame * n);\n"
        "}\n"
    )


def emit_wind_wgsl() -> String:
    """Returns a standalone WGSL wind deformation block matching `flint.procedural.wind_deform`."""
    return (
        "// Flint Engine v5 Wind Deformation (WGSL, adapted from gokayfem/glsl-studies MIT)\n"
        "fn windSection(station: f32, span: f32, pose: vec2<f32>) -> vec2<f32> {\n"
        "    if (span <= 0.0) { return vec2<f32>(0.0, 0.0); }\n"
        "    return pose * smoothstep(0.0, span, station);\n"
        "}\n"
        "fn windRotate(p: vec2<f32>, a: f32) -> vec2<f32> {\n"
        "    let c = cos(a); let s = sin(a);\n"
        "    return vec2<f32>(c * p.x - s * p.y, s * p.x + c * p.y);\n"
        "}\n"
        "fn windDeform(pt: vec3<f32>, anchor: vec3<f32>, frame: mat3x3<f32>, span: f32, pose: vec2<f32>) -> vec3<f32> {\n"
        "    if (span <= 0.0 || (pose.x == 0.0 && pose.y == 0.0)) { return pt; }\n"
        "    var p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) { return pt; }\n"
        "    let sec = windSection(p.z, span, pose);\n"
        "    let rxy = windRotate(p.xy, sec.y) + vec2<f32>(0.0, sec.x);\n"
        "    return anchor + frame * vec3<f32>(rxy.x, rxy.y, p.z);\n"
        "}\n"
        "fn windRestPoint(pt: vec3<f32>, anchor: vec3<f32>, frame: mat3x3<f32>, span: f32, pose: vec2<f32>) -> vec3<f32> {\n"
        "    if (span <= 0.0 || (pose.x == 0.0 && pose.y == 0.0)) { return pt; }\n"
        "    var p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) { return pt; }\n"
        "    let sec = windSection(p.z, span, pose);\n"
        "    let rxy = windRotate(p.xy - vec2<f32>(0.0, sec.x), -sec.y);\n"
        "    return anchor + frame * vec3<f32>(rxy.x, rxy.y, p.z);\n"
        "}\n"
        "fn windDeformNormal(pt: vec3<f32>, nrm: vec3<f32>, anchor: vec3<f32>, frame: mat3x3<f32>, span: f32, pose: vec2<f32>) -> vec3<f32> {\n"
        "    if (span <= 0.0 || (pose.x == 0.0 && pose.y == 0.0)) { return nrm; }\n"
        "    let p = transpose(frame) * (pt - anchor);\n"
        "    if (p.z <= 0.0) { return nrm; }\n"
        "    let u = clamp(p.z / span, 0.0, 1.0);\n"
        "    let slope = 6.0 * u * (1.0 - u) / span;\n"
        "    let ang = windSection(p.z, span, pose).y;\n"
        "    let rad = windRotate(p.xy, ang);\n"
        "    let shear = slope * (pose.y * vec2<f32>(-rad.y, rad.x) + vec2<f32>(0.0, pose.x));\n"
        "    let n0 = transpose(frame) * nrm;\n"
        "    let nxy = windRotate(n0.xy, ang);\n"
        "    let nz = n0.z - dot(nxy, shear);\n"
        "    return normalize(frame * vec3<f32>(nxy.x, nxy.y, nz));\n"
        "}\n"
    )
