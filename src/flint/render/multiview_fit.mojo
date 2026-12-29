"""Sparse metric reconstruction from calibrated images with named pixel tracks.

Right-handed Y-up metres, top-left pixel origin, vertical FOV in degrees.
Cameras can be measured or solved from surveyed 3D-to-2D correspondences.
Only inlier rays participate in the final least-squares fit. No known world
position for a target landmark is required or used.
"""
from std.math import abs, isfinite, sqrt
from flint.core.math import Vec2, Vec3
from flint.render.unrender_fit import (
    UnrenderCamera, project_world_to_pixel, unproject_pixel_at_depth, solve_pnp_6dof,
)


@fieldwise_init
struct PixelMatch(Copyable, ImplicitlyCopyable, Movable):
    var view: Int
    var xy: Vec2


struct LandmarkFit(Copyable, Movable):
    var position: Vec3
    var rms_px: Float32
    var accepted: List[Int]
    var errors_px: List[Float32]
    var reason: String

    def __init__(out self):
        self.position = Vec3()
        self.rms_px = 0
        self.accepted = List[Int]()
        self.errors_px = List[Float32]()
        self.reason = "insufficient parallax or no consensus"


def _error(cam: UnrenderCamera, p: Vec3, pixel: Vec2) -> Float32:
    var hit = project_world_to_pixel(cam, p)
    if not hit[0]:
        return 1.0e15
    return (hit[1] - pixel).length()


def _check(cam: UnrenderCamera, xy: Vec2) raises:
    if not (cam.width > 0 and cam.height > 0 and isfinite(cam.focal_px)
            and cam.focal_px > 0 and cam.fov_y_deg > 0 and cam.fov_y_deg < 179
            and isfinite(cam.eye.length_squared()) and isfinite(cam.yaw_deg)
            and isfinite(cam.pitch_deg) and isfinite(cam.roll_deg)
            and xy.x >= 0 and xy.x < Float32(cam.width) and xy.y >= 0 and xy.y < Float32(cam.height)):
        raise Error("invalid camera or pixel outside the reference")


def fit_reference_camera(
    seed: UnrenderCamera, anchors: List[Vec3], pixels: List[Vec2], tolerance: Float32 = 3.0,
) raises -> UnrenderCamera:
    """Calibrate pose while fixing the measured lens. Refuse a poor consensus."""
    if len(anchors) != len(pixels) or len(pixels) < 4 or not (tolerance > 0 and tolerance < 1e6):
        raise Error("camera calibration needs four or more matching anchors and a pixel tolerance")
    var spread = Float32(0)
    for i in range(len(anchors)):
        _check(seed, pixels[i])
        if not isfinite(anchors[i].length_squared()):
            raise Error("invalid metric anchor")
        for j in range(i):
            if (anchors[i] - anchors[j]).length_squared() < 1e-10:
                raise Error("repeated calibration anchor")
            spread = max(spread, (anchors[i] - anchors[0]).cross(anchors[j] - anchors[0]).length_squared())
    if spread < 1e-10:
        raise Error("collinear calibration anchors")
    var pose = solve_pnp_6dof(anchors, pixels, seed, 48, tolerance)
    var n = 0
    for i in range(len(anchors)):
        if _error(pose.camera, anchors[i], pixels[i]) <= tolerance:
            n += 1
    if n < 4 or n * 2 <= len(anchors):
        raise Error("insufficient camera inliers, check field of view and pose seed")
    return pose.camera


def _refit(cams: List[UnrenderCamera], obs: List[PixelMatch], rays: List[Vec3],
           use: List[Int], fallback: Vec3) -> Vec3:
    # Sum normal equations (I - d d^T) x = (I - d d^T) origin.
    var a = Vec3()
    var b = Vec3()
    var c = Vec3()
    var rhs = Vec3()
    for k in range(len(use)):
        var i = use[k]
        var d = rays[i]
        var p = cams[obs[i].view].eye
        a = a + Vec3(1,0,0) - d * d.x
        b = b + Vec3(0,1,0) - d * d.y
        c = c + Vec3(0,0,1) - d * d.z
        rhs = rhs + p - d * d.dot(p)
    var det = a.dot(b.cross(c))
    if abs(det) < 1e-8:
        return fallback
    return (b.cross(c) * rhs.x + c.cross(a) * rhs.y + a.cross(b) * rhs.z) * (1 / det)


def triangulate_landmark(
    cams: List[UnrenderCamera], obs: List[PixelMatch], tolerance: Float32 = 3.0,
    min_sine: Float32 = 0.0174524,
) raises -> LandmarkFit:
    """Deterministic pair consensus, one vote per camera. Default minimum angle 1 degree."""
    var result = LandmarkFit()
    if not (min_sine > 0 and min_sine < 1 and tolerance > 0 and tolerance < 1e6):
        raise Error("invalid reconstruction threshold")
    var rays = List[Vec3]()
    for i in range(len(obs)):
        var o = obs[i]
        if o.view < 0 or o.view >= len(cams):
            raise Error("unknown camera index")
        for j in range(i):
            if obs[j].view == o.view:
                raise Error("duplicate camera in landmark")
        _check(cams[o.view], o.xy)
        rays.append((unproject_pixel_at_depth(cams[o.view], o.xy, 1) - cams[o.view].eye).normalized())
    var best = Float32(1e30)
    for i in range(len(obs)):
        for j in range(i):
            var a = cams[obs[i].view].eye
            var b = cams[obs[j].view].eye
            var da = rays[i]
            var db = rays[j]
            var cross = da.cross(db)
            var div = cross.length_squared()
            if div < min_sine * min_sine:
                continue
            var ta = (b - a).cross(db).dot(cross) / div
            var tb = (b - a).cross(da).dot(cross) / div
            if ta <= 0 or tb <= 0:
                continue
            var p = (a + da * ta + b + db * tb) * 0.5
            var votes = List[Int]()
            var sq = Float32(0)
            for k in range(len(obs)):
                var e = _error(cams[obs[k].view], p, obs[k].xy)
                if e <= tolerance:
                    votes.append(k)
                    sq += e * e
            if len(votes) > len(result.accepted) or (len(votes) == len(result.accepted) and sq < best):
                best = sq
                result.accepted = votes^
                result.position = p
    if len(result.accepted) < 2 or (len(obs) > 2 and len(result.accepted) * 2 <= len(obs)):
        result.accepted.clear()
        return result^
    var refined = _refit(cams, obs, rays, result.accepted, result.position)
    var sum_sq = Float32(0)
    var valid = True
    for k in range(len(result.accepted)):
        var o = obs[result.accepted[k]]
        var e = _error(cams[o.view], refined, o.xy)
        valid = valid and e <= tolerance
        sum_sq += e * e
    if valid and sum_sq <= best:
        result.position = refined
        best = sum_sq
    for k in range(len(obs)):
        result.errors_px.append(_error(cams[obs[k].view], result.position, obs[k].xy))
    result.rms_px = sqrt(best / Float32(len(result.accepted)))
    result.reason = ""
    return result^
