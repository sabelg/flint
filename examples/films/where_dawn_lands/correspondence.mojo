"""Match a posed skull to two measured screen landmarks with bounded camera steps."""
from std.math import sqrt, min, max, abs
from flint.core.math import Vec3, Mat4
from main import Scene, traveler, ease
from performance import local
from skeleton import pulse


def anchor(w: List[Mat4], offset: Vec3) -> Vec3:
    return traveler() + local(w[4].transform_point(offset))


def track_camera(mut sc: Scene, w: List[Mat4], track: List[Float32], frame: Int):
    var k = frame * 12 + 8
    if track[k] <= 0:
        return
    var weight = (
        pulse(4.99, 5.28, 5.97, 6.07, sc.t)
        + pulse(22.61, 22.88, 25.36, 25.7, sc.t)
        + pulse(36.47, 36.98, 38.12, 38.29, sc.t)
    )
    if weight <= 0:
        return
    var eye = anchor(w, Vec3(0.148, 0.129, -0.094))
    var chin = anchor(w, Vec3(0.119, -0.061, 0))
    var scale = Float32(sc.w) / 1920
    var a = Vec3(track[k] * scale, track[k + 1] * scale, 0)
    var b = Vec3(track[k + 2] * scale, track[k + 3] * scale, 0)
    var start = sc.eye
    var lens = sc.lens
    # Reproject after each change. A trust region prevents a bad detection
    # from moving the camera through the actor or overturning the shot.
    for _ in range(5):
        var e = sc.project(eye)
        var c = sc.project(chin)
        if e.z <= 0 or c.z <= 0:
            break
        var residual = (a - e + b - c) * 0.5
        var zoom = (b.y - a.y) / max(Float32(1), c.y - e.y)
        sc.lens = max(lens * 0.90, min(lens * 1.11, sc.lens * (1 + 0.44 * (zoom - 1))))
        var move = (sc.up * residual.y - sc.right * residual.x) * (0.63 / (e.z * sc.lens))
        var delta = sc.eye + move - start
        sc.eye = start + delta * min(Float32(1), 0.131 / max(Float32(0.001), delta.length()))
    sc.eye = start + (sc.eye - start) * weight
    sc.lens = lens + (sc.lens - lens) * weight


from flint.assets.model import NativeModel
from capture import numbers


def calibration(
    path: String = "examples/films/where_dawn_lands/calibration.txt",
) raises -> List[Float32]:
    var params = numbers(path, 12)
    for i in range(12):
        if abs(params[i]) > 0.2:
            raise Error("Calibration exceeds the camera and shape bounds")
    return params^


def adjust_camera(mut sc: Scene, params: List[Float32], f: Int):
    var shot = 0 if f >= 111 and f < 145 else (
        1 if f >= 183 and f < 231 else (2 if f >= 870 and f < 917 else -1)
    )
    if shot >= 0:
        var i = 3 + 3 * shot
        sc.eye = sc.eye + sc.right * params[i] + sc.up * params[i + 1]
        sc.lens *= 1 + params[i + 2]


def adjust_shape(mut model: NativeModel, params: List[Float32]):
    ref hair = model.meshes[5]
    for i in range(hair.vertex_count()):
        var p = i * 3
        hair.positions[p + 1] += params[0] * ease(1.665, 1.839, hair.positions[p + 1])
        hair.positions[p + 2] *= 1 + params[1]
        for j in range(3):
            var k = i * 4 + j
            hair.colors[k] = UInt8(
                min(Float32(255), Float32(hair.colors[k]) * (1 + params[2]) * (1 + params[2]) + 0.5)
            )
