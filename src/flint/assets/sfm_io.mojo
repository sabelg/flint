"""Pure-Mojo COLMAP & TUM SfM Trajectory / Point-Cloud I/O & Keyframe SLERP Interpolator (`flint.assets.sfm_io`).

100% Pure Mojo 1.2 (clean-room, commercial-safe standard SfM geometry formats):
  - COLMAP text parsers & writers (`cameras.txt`, `images.txt`, `points3D.txt`) supporting
    `SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, and `OPENCV` camera models,
    with exact world-to-camera <-> camera-to-world pose conversion.
  - TUM camera-to-world trajectory parser & writer (`timestamp tx ty tz qx qy qz qw`).
  - OpenCV (`+X right, +Y down, +Z forward`) <-> Flint Y-up (`+X right, +Y up, -Z forward`)
    basis transforms (`opencv_to_flint_pose`, `flint_to_opencv_pose`).
  - Shortest-arc quaternion SLERP + linear translation keyframe trajectory interpolation
    (`interpolate_keyframe_trajectory`) for offline keyframe SLAM playback in Flint Stage3D / Studio.
"""
from std.collections import List
from std.math import acos, cos, max, min, sin, sqrt

from flint.core.math import Quat, Vec3


# ---------------------------------------------------------------------------
# Quaternion & Basis Math Helpers
# ---------------------------------------------------------------------------


@always_inline
def quat_normalize(q: Quat) -> Quat:
    var l = sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
    if l <= Float32(1e-8):
        return Quat.identity()
    var inv = Float32(1.0) / l
    return Quat(q.x * inv, q.y * inv, q.z * inv, q.w * inv)


@always_inline
def quat_conj(q: Quat) -> Quat:
    return Quat(-q.x, -q.y, -q.z, q.w)


@always_inline
def quat_mul(a: Quat, b: Quat) -> Quat:
    return Quat(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    )


@always_inline
def quat_rotate(q_in: Quat, v: Vec3) -> Vec3:
    var q = quat_normalize(q_in)
    var tx = Float32(2.0) * (q.y * v.z - q.z * v.y)
    var ty = Float32(2.0) * (q.z * v.x - q.x * v.z)
    var tz = Float32(2.0) * (q.x * v.y - q.y * v.x)
    return Vec3(
        v.x + q.w * tx + (q.y * tz - q.z * ty),
        v.y + q.w * ty + (q.z * tx - q.x * tz),
        v.z + q.w * tz + (q.x * ty - q.y * tx),
    )


def quat_slerp_shortest(a_in: Quat, b_in: Quat, t_in: Float32) -> Quat:
    var a = quat_normalize(a_in)
    var b = quat_normalize(b_in)
    var t = max(Float32(0.0), min(Float32(1.0), t_in))
    var dot = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w
    if dot < Float32(0.0):
        b = Quat(-b.x, -b.y, -b.z, -b.w)
        dot = -dot
    if dot > Float32(0.9995):
        return quat_normalize(
            Quat(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t,
            )
        )
    var theta = acos(min(Float32(1.0), max(Float32(-1.0), dot)))
    var sin_t = sin(theta)
    var w0 = sin((Float32(1.0) - t) * theta) / sin_t
    var w1 = sin(t * theta) / sin_t
    return quat_normalize(
        Quat(
            a.x * w0 + b.x * w1,
            a.y * w0 + b.y * w1,
            a.z * w0 + b.z * w1,
            a.w * w0 + b.w * w1,
        )
    )


def opencv_to_flint_pose(pos_cv: Vec3, rot_cv_c2w: Quat) -> Tuple[Vec3, Quat]:
    """Converts camera-to-world pose from OpenCV (+X right, +Y down, +Z fwd) to Flint (+X right, +Y up, -Z fwd).

    Basis change matrix S = diag(1, -1, -1) is a 180-deg rotation around +X: q_x180 = (1, 0, 0, 0).
    Thus p_flint = S * p_cv and R_flint = S * R_cv * S^T = q_x180 * rot_cv * q_x180^{-1}.
    """
    var p = Vec3(pos_cv.x, -pos_cv.y, -pos_cv.z)
    var qx = Quat(1.0, 0.0, 0.0, 0.0)
    var r = quat_normalize(quat_mul(quat_mul(qx, rot_cv_c2w), quat_conj(qx)))
    return (p, r)


def flint_to_opencv_pose(pos_flint: Vec3, rot_flint_c2w: Quat) -> Tuple[Vec3, Quat]:
    """Inverse of `opencv_to_flint_pose` (involution since S = S^{-1})."""
    return opencv_to_flint_pose(pos_flint, rot_flint_c2w)


# ---------------------------------------------------------------------------
# SfM Scene Data Structures
# ---------------------------------------------------------------------------


struct SfmCameraIntrinsics(Copyable, Movable):
    var camera_id: Int
    var model: String
    var width: Int
    var height: Int
    var fx: Float32
    var fy: Float32
    var cx: Float32
    var cy: Float32
    var k1: Float32
    var k2: Float32

    def __init__(
        out self,
        camera_id: Int = 1,
        model: String = "PINHOLE",
        width: Int = 1024,
        height: Int = 768,
        fx: Float32 = Float32(800.0),
        fy: Float32 = Float32(800.0),
        cx: Float32 = Float32(512.0),
        cy: Float32 = Float32(384.0),
        k1: Float32 = Float32(0.0),
        k2: Float32 = Float32(0.0),
    ):
        self.camera_id = camera_id
        self.model = model
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.k1 = k1
        self.k2 = k2


struct SfmImagePose(Copyable, Movable):
    var image_id: Int
    var camera_id: Int
    var name: String
    var timestamp: Float64
    var pos_c2w: Vec3
    var rot_c2w: Quat
    var is_keyframe: Bool

    def __init__(
        out self,
        image_id: Int = 1,
        camera_id: Int = 1,
        name: String = "frame_0000.png",
        timestamp: Float64 = 0.0,
        pos_c2w: Vec3 = Vec3(),
        rot_c2w: Quat = Quat.identity(),
        is_keyframe: Bool = True,
    ):
        self.image_id = image_id
        self.camera_id = camera_id
        self.name = name
        self.timestamp = timestamp
        self.pos_c2w = pos_c2w
        self.rot_c2w = quat_normalize(rot_c2w)
        self.is_keyframe = is_keyframe


@fieldwise_init
struct SfmPoint3D(Copyable, ImplicitlyCopyable, Movable):
    var point_id: Int
    var pos: Vec3
    var rgb: Vec3
    var error: Float32


struct SfmScene(Copyable, Movable):
    var cameras: List[SfmCameraIntrinsics]
    var poses: List[SfmImagePose]
    var points: List[SfmPoint3D]

    def __init__(out self):
        self.cameras = List[SfmCameraIntrinsics]()
        self.poses = List[SfmImagePose]()
        self.points = List[SfmPoint3D]()

    def find_camera_idx(self, camera_id: Int) -> Int:
        for i in range(len(self.cameras)):
            if self.cameras[i].camera_id == camera_id:
                return i
        return 0 if len(self.cameras) > 0 else -1


# ---------------------------------------------------------------------------
# Lightweight ASCII Whitespace Tokenizer
# ---------------------------------------------------------------------------


def _split_lines(text: String) -> List[String]:
    var out = List[String]()
    var b = text.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == 10:  # '\n'
            var end = i
            if end > start and b[end - 1] == 13:
                end -= 1
            out.append(String(text[byte=start:end]))
            start = i + 1
    if start < len(b):
        var end = len(b)
        if end > start and b[end - 1] == 13:
            end -= 1
        out.append(String(text[byte=start:end]))
    return out^


def _split_ws(line: String) -> List[String]:
    var out = List[String]()
    var b = line.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 13):
            i += 1
        if i >= n:
            break
        var s = i
        while i < n and b[i] != 32 and b[i] != 9 and b[i] != 13:
            i += 1
        out.append(String(line[byte=s:i]))
    return out^


def _parse_int(tok: String, default_val: Int = 0) -> Int:
    try:
        return Int(tok)
    except:
        return default_val


def _parse_f64(tok: String, default_val: Float64 = 0.0) -> Float64:
    try:
        return Float64(tok)
    except:
        return default_val


def _parse_f32(tok: String, default_val: Float32 = Float32(0.0)) -> Float32:
    return Float32(_parse_f64(tok, Float64(default_val)))


# ---------------------------------------------------------------------------
# 1. COLMAP Text I/O (`cameras.txt`, `images.txt`, `points3D.txt`)
# ---------------------------------------------------------------------------


def parse_colmap_cameras_txt(text: String) -> List[SfmCameraIntrinsics]:
    var out = List[SfmCameraIntrinsics]()
    var lines = _split_lines(text)
    for li in range(len(lines)):
        var toks = _split_ws(lines[li])
        if len(toks) < 7 or toks[0].startswith("#"):
            continue
        var cid = _parse_int(toks[0], 1)
        var model = toks[1]
        var w = _parse_int(toks[2], 1024)
        var h = _parse_int(toks[3], 768)
        var fx = _parse_f32(toks[4], Float32(w))
        var fy = fx
        var cx = Float32(w) * Float32(0.5)
        var cy = Float32(h) * Float32(0.5)
        var k1 = Float32(0.0)
        var k2 = Float32(0.0)
        if model == "SIMPLE_PINHOLE":
            cx = _parse_f32(toks[5], cx)
            cy = _parse_f32(toks[6], cy)
        elif model == "SIMPLE_RADIAL" and len(toks) >= 8:
            cx = _parse_f32(toks[5], cx)
            cy = _parse_f32(toks[6], cy)
            k1 = _parse_f32(toks[7], Float32(0.0))
        elif model == "RADIAL" and len(toks) >= 9:
            cx = _parse_f32(toks[5], cx)
            cy = _parse_f32(toks[6], cy)
            k1 = _parse_f32(toks[7], Float32(0.0))
            k2 = _parse_f32(toks[8], Float32(0.0))
        elif len(toks) >= 8:
            # PINHOLE / OPENCV
            fy = _parse_f32(toks[5], fx)
            cx = _parse_f32(toks[6], cx)
            cy = _parse_f32(toks[7], cy)
            if len(toks) >= 10:
                k1 = _parse_f32(toks[8], Float32(0.0))
                k2 = _parse_f32(toks[9], Float32(0.0))
        out.append(SfmCameraIntrinsics(cid, model, w, h, fx, fy, cx, cy, k1, k2))
    return out^


def parse_colmap_images_txt(text: String) -> List[SfmImagePose]:
    """Parses COLMAP `images.txt` (world-to-camera QW QX QY QZ TX TY TZ) into camera-to-world poses."""
    var out = List[SfmImagePose]()
    var lines = _split_lines(text)
    var expect_pose = True
    var frame_idx = 0
    for li in range(len(lines)):
        var raw = lines[li]
        var toks = _split_ws(raw)
        if len(toks) == 0:
            if not expect_pose:
                expect_pose = True
            continue
        if toks[0].startswith("#"):
            continue
        if not expect_pose:
            # Second line of each COLMAP image entry holds 2D keypoints; skip cleanly
            expect_pose = True
            continue
        if len(toks) >= 10:
            var img_id = _parse_int(toks[0], frame_idx + 1)
            var qw = _parse_f32(toks[1], Float32(1.0))
            var qx = _parse_f32(toks[2], Float32(0.0))
            var qy = _parse_f32(toks[3], Float32(0.0))
            var qz = _parse_f32(toks[4], Float32(0.0))
            var tx = _parse_f32(toks[5], Float32(0.0))
            var ty = _parse_f32(toks[6], Float32(0.0))
            var tz = _parse_f32(toks[7], Float32(0.0))
            var cam_id = _parse_int(toks[8], 1)
            var name = toks[9]

            # Convert COLMAP world-to-camera (R_w2c, t_w2c) -> camera-to-world (R_c2w = R^T, C = -R^T * t)
            var q_w2c = quat_normalize(Quat(qx, qy, qz, qw))
            var q_c2w = quat_conj(q_w2c)
            var t_w2c = Vec3(tx, ty, tz)
            var rot_t = quat_rotate(q_c2w, t_w2c)
            var c_world = Vec3(-rot_t.x, -rot_t.y, -rot_t.z)
            out.append(SfmImagePose(img_id, cam_id, name, Float64(frame_idx), c_world, q_c2w, True))
            frame_idx += 1
            expect_pose = False
    return out^


def parse_colmap_points3d_txt(text: String) -> List[SfmPoint3D]:
    var out = List[SfmPoint3D]()
    var lines = _split_lines(text)
    for li in range(len(lines)):
        var toks = _split_ws(lines[li])
        if len(toks) < 8 or toks[0].startswith("#"):
            continue
        var pid = _parse_int(toks[0], len(out) + 1)
        var pos = Vec3(_parse_f32(toks[1]), _parse_f32(toks[2]), _parse_f32(toks[3]))
        var rgb = Vec3(
            _parse_f32(toks[4]) / Float32(255.0),
            _parse_f32(toks[5]) / Float32(255.0),
            _parse_f32(toks[6]) / Float32(255.0),
        )
        var err = _parse_f32(toks[7])
        out.append(SfmPoint3D(pid, pos, rgb, err))
    return out^


def export_colmap_cameras_txt(cameras: List[SfmCameraIntrinsics]) -> String:
    var out = String("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
    for i in range(len(cameras)):
        ref c = cameras[i]
        out += (
            String(c.camera_id) + " PINHOLE " + String(c.width) + " " + String(c.height) + " "
            + String(Float64(c.fx)) + " " + String(Float64(c.fy)) + " "
            + String(Float64(c.cx)) + " " + String(Float64(c.cy)) + "\n"
        )
    return out^


def export_colmap_images_txt(poses: List[SfmImagePose]) -> String:
    """Exports camera-to-world poses in standard COLMAP `images.txt` world-to-camera format."""
    var out = String("# Image list with two lines of data per image:\n#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
    for i in range(len(poses)):
        ref p = poses[i]
        var q_w2c = quat_conj(quat_normalize(p.rot_c2w))
        var rc = quat_rotate(q_w2c, p.pos_c2w)
        var t_w2c = Vec3(-rc.x, -rc.y, -rc.z)
        out += (
            String(p.image_id) + " "
            + String(Float64(q_w2c.w)) + " " + String(Float64(q_w2c.x)) + " "
            + String(Float64(q_w2c.y)) + " " + String(Float64(q_w2c.z)) + " "
            + String(Float64(t_w2c.x)) + " " + String(Float64(t_w2c.y)) + " " + String(Float64(t_w2c.z)) + " "
            + String(p.camera_id) + " " + p.name + "\n\n"
        )
    return out^


def export_colmap_points3d_txt(points: List[SfmPoint3D]) -> String:
    var out = String("# 3D point list with one line of data per point:\n#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]\n")
    for i in range(len(points)):
        ref pt = points[i]
        var r = max(0, min(255, Int(pt.rgb.x * Float32(255.0) + Float32(0.5))))
        var g = max(0, min(255, Int(pt.rgb.y * Float32(255.0) + Float32(0.5))))
        var b = max(0, min(255, Int(pt.rgb.z * Float32(255.0) + Float32(0.5))))
        out += (
            String(pt.point_id) + " "
            + String(Float64(pt.pos.x)) + " " + String(Float64(pt.pos.y)) + " " + String(Float64(pt.pos.z)) + " "
            + String(r) + " " + String(g) + " " + String(b) + " " + String(Float64(pt.error)) + "\n"
        )
    return out^


# ---------------------------------------------------------------------------
# 2. TUM Trajectory I/O & Keyframe SLERP Interpolation
# ---------------------------------------------------------------------------


def parse_tum_trajectory(text: String) -> List[SfmImagePose]:
    """Parses TUM trajectory (`timestamp tx ty tz qx qy qz qw` camera-to-world)."""
    var out = List[SfmImagePose]()
    var lines = _split_lines(text)
    var idx = 0
    for li in range(len(lines)):
        var toks = _split_ws(lines[li])
        if len(toks) < 8 or toks[0].startswith("#"):
            continue
        var ts = _parse_f64(toks[0], Float64(idx))
        var pos = Vec3(_parse_f32(toks[1]), _parse_f32(toks[2]), _parse_f32(toks[3]))
        var rot = quat_normalize(
            Quat(_parse_f32(toks[4]), _parse_f32(toks[5]), _parse_f32(toks[6]), _parse_f32(toks[7], Float32(1.0)))
        )
        out.append(SfmImagePose(idx + 1, 1, "frame_" + String(idx), ts, pos, rot, True))
        idx += 1
    return out^


def export_tum_trajectory(poses: List[SfmImagePose]) -> String:
    var out = String("# timestamp tx ty tz qx qy qz qw\n")
    for i in range(len(poses)):
        ref p = poses[i]
        var q = quat_normalize(p.rot_c2w)
        out += (
            String(p.timestamp) + " "
            + String(Float64(p.pos_c2w.x)) + " " + String(Float64(p.pos_c2w.y)) + " " + String(Float64(p.pos_c2w.z)) + " "
            + String(Float64(q.x)) + " " + String(Float64(q.y)) + " " + String(Float64(q.z)) + " " + String(Float64(q.w)) + "\n"
        )
    return out^


def interpolate_keyframe_trajectory(
    keyframes: List[SfmImagePose],
    target_timestamps: List[Float64],
) -> List[SfmImagePose]:
    """Interpolates arbitrary frame timestamps between sorted keyframes via SLERP + linear translation."""
    var out = List[SfmImagePose](capacity=len(target_timestamps))
    var nk = len(keyframes)
    if nk == 0:
        return out^
    if nk == 1:
        for i in range(len(target_timestamps)):
            out.append(
                SfmImagePose(
                    i + 1,
                    keyframes[0].camera_id,
                    "interp_" + String(i),
                    target_timestamps[i],
                    keyframes[0].pos_c2w,
                    keyframes[0].rot_c2w,
                    False,
                )
            )
        return out^

    var k = 0
    for ti in range(len(target_timestamps)):
        var ts = target_timestamps[ti]
        if ts <= keyframes[0].timestamp:
            out.append(
                SfmImagePose(
                    ti + 1,
                    keyframes[0].camera_id,
                    "interp_" + String(ti),
                    ts,
                    keyframes[0].pos_c2w,
                    keyframes[0].rot_c2w,
                    ts == keyframes[0].timestamp,
                )
            )
            continue
        if ts >= keyframes[nk - 1].timestamp:
            out.append(
                SfmImagePose(
                    ti + 1,
                    keyframes[nk - 1].camera_id,
                    "interp_" + String(ti),
                    ts,
                    keyframes[nk - 1].pos_c2w,
                    keyframes[nk - 1].rot_c2w,
                    ts == keyframes[nk - 1].timestamp,
                )
            )
            continue
        while k + 1 < nk and keyframes[k + 1].timestamp < ts:
            k += 1
        ref a = keyframes[k]
        ref b = keyframes[k + 1]
        var dt = max(1e-9, b.timestamp - a.timestamp)
        var alpha = Float32((ts - a.timestamp) / dt)
        var pos = a.pos_c2w * (Float32(1.0) - alpha) + b.pos_c2w * alpha
        var rot = quat_slerp_shortest(a.rot_c2w, b.rot_c2w, alpha)
        var exact_kf = (alpha <= Float32(1e-5)) or (alpha >= Float32(1.0 - 1e-5))
        out.append(SfmImagePose(ti + 1, a.camera_id, "interp_" + String(ti), ts, pos, rot, exact_kf))
    return out^
