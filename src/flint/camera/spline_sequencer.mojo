"""Cinematic Catmull-Rom FPV Drone Spline Sequencer & Camera-Velocity Motion Blur (`flint.camera.spline_sequencer`).

100% Pure Mojo 1.2:
  - Smooth Catmull-Rom spline camera sequencer (`DroneKeyframe`, `DroneSplinePath`,
    `evaluate_drone_spline`) with keyframed world position, look-at target, bank/roll angle,
    FOV, and analytical finite-difference linear velocity (`vel_mps`).
  - Built-in 4-beat waterfront drone choreography (`build_waterfront_flyover_path`):
    low water skim -> harbor rise -> banked Ferris-wheel swoop -> steep Landmark tower climb.
  - Per-pixel directional camera-velocity motion blur (`apply_velocity_motion_blur`) emphasizing
    low-altitude water-skimming streaks while keeping distant horizon landmarks sharp.
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt

from flint.core.math import Vec3


@fieldwise_init
struct DroneKeyframe(Copyable, ImplicitlyCopyable, Movable):
    var time_sec: Float32
    var pos: Vec3
    var look_at: Vec3
    var roll_deg: Float32
    var fov_deg: Float32


@fieldwise_init
struct DroneCameraState(Copyable, ImplicitlyCopyable, Movable):
    var time_sec: Float32
    var pos: Vec3
    var forward: Vec3
    var right: Vec3
    var up: Vec3
    var vel_mps: Vec3
    var speed_mps: Float32
    var roll_deg: Float32
    var fov_deg: Float32


struct DroneSplinePath(Copyable, Movable):
    var name: String
    var keyframes: List[DroneKeyframe]

    def __init__(out self, name: String = "flyover"):
        self.name = name
        self.keyframes = List[DroneKeyframe]()

    def duration_sec(self) -> Float32:
        if len(self.keyframes) == 0:
            return Float32(0.0)
        return self.keyframes[len(self.keyframes) - 1].time_sec


@always_inline
def _safe_norm(v: Vec3) -> Vec3:
    var l = sqrt(v.x * v.x + v.y * v.y + v.z * v.z)
    if l <= Float32(1e-8):
        return Vec3(0.0, 0.0, -1.0)
    var inv = Float32(1.0) / l
    return Vec3(v.x * inv, v.y * inv, v.z * inv)


@always_inline
def _cross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@always_inline
def _catmull_rom_f32(p0: Float32, p1: Float32, p2: Float32, p3: Float32, t: Float32) -> Float32:
    var t2 = t * t
    var t3 = t2 * t
    return Float32(0.5) * (
        (Float32(2.0) * p1)
        + (-p0 + p2) * t
        + (Float32(2.0) * p0 - Float32(5.0) * p1 + Float32(4.0) * p2 - p3) * t2
        + (-p0 + Float32(3.0) * p1 - Float32(3.0) * p2 + p3) * t3
    )


@always_inline
def _catmull_rom_v3(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: Float32) -> Vec3:
    return Vec3(
        _catmull_rom_f32(p0.x, p1.x, p2.x, p3.x, t),
        _catmull_rom_f32(p0.y, p1.y, p2.y, p3.y, t),
        _catmull_rom_f32(p0.z, p1.z, p2.z, p3.z, t),
    )


def _eval_raw(path: DroneSplinePath, t_sec: Float32) -> Tuple[Vec3, Vec3, Float32, Float32]:
    var n = len(path.keyframes)
    if n == 0:
        return (Vec3(0.0, 5.0, 100.0), Vec3(0.0, 20.0, -150.0), Float32(0.0), Float32(55.0))
    if n == 1 or t_sec <= path.keyframes[0].time_sec:
        var k0 = path.keyframes[0]
        return (k0.pos, k0.look_at, k0.roll_deg, k0.fov_deg)
    if t_sec >= path.keyframes[n - 1].time_sec:
        var kl = path.keyframes[n - 1]
        return (kl.pos, kl.look_at, kl.roll_deg, kl.fov_deg)

    var seg = 0
    while seg + 1 < n and path.keyframes[seg + 1].time_sec < t_sec:
        seg += 1
    var i0 = max(0, seg - 1)
    var i1 = seg
    var i2 = min(n - 1, seg + 1)
    var i3 = min(n - 1, seg + 2)
    var dt = max(Float32(1e-5), path.keyframes[i2].time_sec - path.keyframes[i1].time_sec)
    var u = max(Float32(0.0), min(Float32(1.0), (t_sec - path.keyframes[i1].time_sec) / dt))

    var pos = _catmull_rom_v3(path.keyframes[i0].pos, path.keyframes[i1].pos, path.keyframes[i2].pos, path.keyframes[i3].pos, u)
    var tgt = _catmull_rom_v3(path.keyframes[i0].look_at, path.keyframes[i1].look_at, path.keyframes[i2].look_at, path.keyframes[i3].look_at, u)
    var roll = _catmull_rom_f32(path.keyframes[i0].roll_deg, path.keyframes[i1].roll_deg, path.keyframes[i2].roll_deg, path.keyframes[i3].roll_deg, u)
    var fov = _catmull_rom_f32(path.keyframes[i0].fov_deg, path.keyframes[i1].fov_deg, path.keyframes[i2].fov_deg, path.keyframes[i3].fov_deg, u)
    return (pos, tgt, roll, max(Float32(20.0), min(Float32(110.0), fov)))


def evaluate_drone_spline(path: DroneSplinePath, t_sec: Float32) -> DroneCameraState:
    """Evaluates position, banked camera basis `(right, up, forward)`, velocity & FOV at `t_sec`."""
    var r0 = _eval_raw(path, t_sec)
    var eps = Float32(0.02)
    var dur = path.duration_sec()
    var ta = max(Float32(0.0), t_sec - eps)
    var tb = min(dur, t_sec + eps)
    var ra = _eval_raw(path, ta)
    var rb = _eval_raw(path, tb)
    var dt = max(Float32(1e-4), tb - ta)
    var vel = (rb[0] - ra[0]) * (Float32(1.0) / dt)
    var spd = sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)

    var fwd = _safe_norm(r0[1] - r0[0])
    var world_up = Vec3(0.0, 1.0, 0.0)
    var right0 = _safe_norm(_cross(fwd, world_up))
    var up0 = _safe_norm(_cross(right0, fwd))

    # Apply smooth FPV drone roll/bank around forward axis
    var roll_rad = r0[2] * Float32(0.0174532925)
    var cr = cos(roll_rad)
    var sr = sin(roll_rad)
    var right = right0 * cr + up0 * sr
    var up = up0 * cr - right0 * sr
    return DroneCameraState(t_sec, r0[0], fwd, right, up, vel, spd, r0[2], r0[3])


def build_waterfront_flyover_path() -> DroneSplinePath:
    """4-beat 26-second Yokohama waterfront drone choreography (water skim -> harbor -> wheel -> climb)."""
    var p = DroneSplinePath("yokohama_waterfront_fpv")
    # Beat 0 (0s): Low skim inches/meters above bay water racing toward skyline
    p.keyframes.append(DroneKeyframe(0.0, Vec3(10.0, 3.0, 360.0), Vec3(10.0, 52.0, -180.0), 0.0, 58.0))
    # Beat 1 (6s): Rising smoothly over moored harbor boats toward the waterfront
    p.keyframes.append(DroneKeyframe(6.0, Vec3(20.0, 16.0, 180.0), Vec3(25.0, 60.0, -160.0), -4.0, 55.0))
    # Beat 2 (14s): Banked rightward swoop closely past Cosmo Clock 21 Ferris wheel
    p.keyframes.append(DroneKeyframe(14.0, Vec3(135.0, 48.0, -25.0), Vec3(65.0, 68.0, -155.0), 11.0, 52.0))
    # Beat 3 (20s): Climbing past Landmark Tower upper facade
    p.keyframes.append(DroneKeyframe(20.0, Vec3(25.0, 165.0, -60.0), Vec3(-80.0, 135.0, -220.0), -6.0, 56.0))
    # Beat 4 (26s): High aerial reveal above the 296m tower and bay sprawl
    p.keyframes.append(DroneKeyframe(26.0, Vec3(-60.0, 330.0, 40.0), Vec3(-40.0, 80.0, -260.0), 0.0, 60.0))
    return p^


def apply_velocity_motion_blur(
    pixels: List[UInt32],
    width: Int,
    height: Int,
    speed_mps: Float32,
    altitude_m: Float32,
    samples: Int = 7,
) -> List[UInt32]:
    """Applies radial camera-velocity motion blur (strongest on low-altitude water foreground)."""
    var w = max(1, width)
    var h = max(1, height)
    var n = w * h
    if len(pixels) < n or speed_mps < Float32(1.0) or samples <= 1:
        return pixels.copy()

    # Low-altitude water skim amplifies foreground angular velocity dramatically
    var alt_boost = Float32(1.0) / max(Float32(0.35), min(Float32(6.0), altitude_m * Float32(0.12)))
    var strength = min(Float32(0.18), speed_mps * Float32(0.0018) * alt_boost)
    if strength < Float32(0.002):
        return pixels.copy()

    var out = List[UInt32](capacity=n)
    var cx = Float32(w) * Float32(0.5)
    var cy = Float32(h) * Float32(0.46)
    var ns = max(2, samples)
    var inv_ns = Float32(1.0) / Float32(ns)

    for y in range(h):
        # Foreground bottom half (bay water) gets stronger radial streak than distant upper sky
        var fy = Float32(y) / Float32(h)
        var fg_weight = Float32(0.20) + Float32(1.35) * max(Float32(0.0), fy - Float32(0.42))
        var dy = Float32(y) - cy
        for x in range(w):
            var dx = Float32(x) - cx
            var vx = dx * strength * fg_weight
            var vy = dy * strength * fg_weight
            if abs(vx) + abs(vy) < Float32(0.5):
                out.append(pixels[y * w + x])
                continue
            var rr = Float32(0.0)
            var gg = Float32(0.0)
            var bb = Float32(0.0)
            for s in range(ns):
                var frac = Float32(s) / Float32(ns - 1) - Float32(0.5)
                var sx = max(0, min(w - 1, Int(floor(Float32(x) + vx * frac + Float32(0.5)))))
                var sy = max(0, min(h - 1, Int(floor(Float32(y) + vy * frac + Float32(0.5)))))
                var p = pixels[sy * w + sx]
                rr += Float32((p >> 16) & 255)
                gg += Float32((p >> 8) & 255)
                bb += Float32(p & 255)
            out.append(
                (UInt32(255) << 24)
                | (UInt32(min(255, Int(rr * inv_ns + Float32(0.5)))) << 16)
                | (UInt32(min(255, Int(gg * inv_ns + Float32(0.5)))) << 8)
                | UInt32(min(255, Int(bb * inv_ns + Float32(0.5))))
            )
    return out^
