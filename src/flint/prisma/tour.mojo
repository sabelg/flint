"""Studio poses and gallery routes for general-purpose Flint camera tours."""
from std.math import atan2, sin, cos
from flint.core.math import Vec3
from flint.camera.tour_path import TourPath
from flint.camera.guided_tour import TourCursor, TOUR_SEEK
from flint.prisma.geometry import PI, require


def studio_tour(data: List[Float32], target: Vec3) raises -> TourPath:
    var path = TourPath()
    var arm = Vec3(data[0], data[1], data[2]) - target
    var fov = 2 * atan2(data[12], Float32(1)) * 180 / PI
    var names = ["Overview", "Right profile", "High angle", "Left profile", "Return"]
    var angles: List[Float32] = [0, 0.74, 0.12, -0.77, 0]
    for j in range(5):
        var a = angles[j]
        var delta = Vec3(arm.x * cos(a) + arm.z * sin(a), arm.y, arm.z * cos(a) - arm.x * sin(a))
        if j == 2:
            delta.y += arm.length() * 0.45
        path.add(names[j], Float32(j) * 3, target + delta, target, fov, Float32(0.4 if j < 4 else 0.0))
    return path^


def position_camera(mut data: List[Float32], path: TourPath, seconds: Float32) raises -> Vec3:
    require(len(data) > 37 and data[37] == 0, "Tours require perspective projection")
    require(seconds >= 0 and seconds <= path.duration(), "Tour position outside duration")
    var cursor = TourCursor()
    _ = path.update(cursor, TOUR_SEEK, seconds)
    var camera = path.sample(cursor)
    for i in range(13):
        data[i] = camera[i]
    return Vec3(camera[13], camera[14], camera[15])
