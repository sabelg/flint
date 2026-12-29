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
from std.memory import bitcast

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
    var p1: Float32
    var p2: Float32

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
        p1: Float32 = Float32(0.0),
        p2: Float32 = Float32(0.0),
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
        self.p1 = p1
        self.p2 = p2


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


# ---------------------------------------------------------------------------
# 4. Binary COLMAP I/O (`cameras.bin`, `images.bin`, `points3D.bin`)
#    Preserves OPENCV/RADIAL distortion params & 2D-3D TRACK[] observations.
# ---------------------------------------------------------------------------

comptime COLMAP_MODEL_SIMPLE_PINHOLE: Int = 0
comptime COLMAP_MODEL_PINHOLE: Int = 1
comptime COLMAP_MODEL_SIMPLE_RADIAL: Int = 2
comptime COLMAP_MODEL_RADIAL: Int = 3
comptime COLMAP_MODEL_OPENCV: Int = 4


@fieldwise_init
struct SfmPoint2D(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var point3d_id: Int64


@fieldwise_init
struct SfmTrackObs(Copyable, ImplicitlyCopyable, Movable):
    var image_id: Int
    var point2d_idx: Int


struct SfmBinaryImage(Copyable, Movable):
    var pose: SfmImagePose
    var points2d: List[SfmPoint2D]

    def __init__(out self, pose: SfmImagePose = SfmImagePose()):
        self.pose = pose.copy()
        self.points2d = List[SfmPoint2D]()


struct SfmTrackedPoint3D(Copyable, Movable):
    var point: SfmPoint3D
    var track: List[SfmTrackObs]

    def __init__(out self, point: SfmPoint3D = SfmPoint3D(0, Vec3(), Vec3(), Float32(0.0))):
        self.point = point
        self.track = List[SfmTrackObs]()


def _bin_w_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _bin_w_i32(mut out: List[UInt8], v: Int32):
    _bin_w_u32(out, bitcast[DType.uint32](v))


def _bin_w_u64(mut out: List[UInt8], v: UInt64):
    for s in range(8):
        out.append(UInt8((v >> UInt64(s * 8)) & UInt64(0xFF)))


def _bin_w_i64(mut out: List[UInt8], v: Int64):
    _bin_w_u64(out, bitcast[DType.uint64](v))


def _bin_w_f64(mut out: List[UInt8], v: Float64):
    _bin_w_u64(out, bitcast[DType.uint64](v))


def _bin_r_u32(buf: List[UInt8], mut pos: Int) -> UInt32:
    var v = (
        UInt32(buf[pos])
        | (UInt32(buf[pos + 1]) << UInt32(8))
        | (UInt32(buf[pos + 2]) << UInt32(16))
        | (UInt32(buf[pos + 3]) << UInt32(24))
    )
    pos += 4
    return v


def _bin_r_i32(buf: List[UInt8], mut pos: Int) -> Int32:
    return bitcast[DType.int32](_bin_r_u32(buf, pos))


def _bin_r_u64(buf: List[UInt8], mut pos: Int) -> UInt64:
    var v = UInt64(0)
    for s in range(8):
        v |= UInt64(buf[pos + s]) << UInt64(s * 8)
    pos += 8
    return v


def _bin_r_i64(buf: List[UInt8], mut pos: Int) -> Int64:
    return bitcast[DType.int64](_bin_r_u64(buf, pos))


def _bin_r_f64(buf: List[UInt8], mut pos: Int) -> Float64:
    return bitcast[DType.float64](_bin_r_u64(buf, pos))


def _colmap_model_id(name: String) -> Int:
    if name == "SIMPLE_PINHOLE":
        return COLMAP_MODEL_SIMPLE_PINHOLE
    if name == "PINHOLE":
        return COLMAP_MODEL_PINHOLE
    if name == "SIMPLE_RADIAL":
        return COLMAP_MODEL_SIMPLE_RADIAL
    if name == "RADIAL":
        return COLMAP_MODEL_RADIAL
    if name == "OPENCV":
        return COLMAP_MODEL_OPENCV
    return COLMAP_MODEL_PINHOLE


def _colmap_model_name(model_id: Int) -> String:
    if model_id == COLMAP_MODEL_SIMPLE_PINHOLE:
        return "SIMPLE_PINHOLE"
    if model_id == COLMAP_MODEL_PINHOLE:
        return "PINHOLE"
    if model_id == COLMAP_MODEL_SIMPLE_RADIAL:
        return "SIMPLE_RADIAL"
    if model_id == COLMAP_MODEL_RADIAL:
        return "RADIAL"
    if model_id == COLMAP_MODEL_OPENCV:
        return "OPENCV"
    return "PINHOLE"


def _colmap_model_num_params(model_id: Int) -> Int:
    if model_id == COLMAP_MODEL_SIMPLE_PINHOLE:
        return 3
    if model_id == COLMAP_MODEL_PINHOLE:
        return 4
    if model_id == COLMAP_MODEL_SIMPLE_RADIAL:
        return 4
    if model_id == COLMAP_MODEL_RADIAL:
        return 5
    if model_id == COLMAP_MODEL_OPENCV:
        return 8
    return 4


def write_colmap_cameras_bin(cameras: List[SfmCameraIntrinsics]) -> List[UInt8]:
    """Serialize cameras to binary COLMAP `cameras.bin` preserving OPENCV/RADIAL distortion."""
    var out = List[UInt8]()
    _bin_w_u64(out, UInt64(len(cameras)))
    for i in range(len(cameras)):
        ref c = cameras[i]
        var mid = _colmap_model_id(c.model)
        _bin_w_i32(out, Int32(c.camera_id))
        _bin_w_i32(out, Int32(mid))
        _bin_w_u64(out, UInt64(c.width))
        _bin_w_u64(out, UInt64(c.height))
        if mid == COLMAP_MODEL_SIMPLE_PINHOLE:
            _bin_w_f64(out, Float64(c.fx))
            _bin_w_f64(out, Float64(c.cx))
            _bin_w_f64(out, Float64(c.cy))
        elif mid == COLMAP_MODEL_PINHOLE:
            _bin_w_f64(out, Float64(c.fx))
            _bin_w_f64(out, Float64(c.fy))
            _bin_w_f64(out, Float64(c.cx))
            _bin_w_f64(out, Float64(c.cy))
        elif mid == COLMAP_MODEL_SIMPLE_RADIAL:
            _bin_w_f64(out, Float64(c.fx))
            _bin_w_f64(out, Float64(c.cx))
            _bin_w_f64(out, Float64(c.cy))
            _bin_w_f64(out, Float64(c.k1))
        elif mid == COLMAP_MODEL_RADIAL:
            _bin_w_f64(out, Float64(c.fx))
            _bin_w_f64(out, Float64(c.cx))
            _bin_w_f64(out, Float64(c.cy))
            _bin_w_f64(out, Float64(c.k1))
            _bin_w_f64(out, Float64(c.k2))
        else:
            # OPENCV: fx, fy, cx, cy, k1, k2, p1, p2
            _bin_w_f64(out, Float64(c.fx))
            _bin_w_f64(out, Float64(c.fy))
            _bin_w_f64(out, Float64(c.cx))
            _bin_w_f64(out, Float64(c.cy))
            _bin_w_f64(out, Float64(c.k1))
            _bin_w_f64(out, Float64(c.k2))
            _bin_w_f64(out, Float64(c.p1))
            _bin_w_f64(out, Float64(c.p2))
    return out^


def parse_colmap_cameras_bin(data: List[UInt8]) -> List[SfmCameraIntrinsics]:
    """Parse binary COLMAP `cameras.bin` preserving OPENCV/RADIAL distortion parameters."""
    var out = List[SfmCameraIntrinsics]()
    if len(data) < 8:
        return out^
    var pos = 0
    var n_cams = Int(_bin_r_u64(data, pos))
    for _ in range(n_cams):
        if pos + 24 > len(data):
            return List[SfmCameraIntrinsics]()
        var cid = Int(_bin_r_i32(data, pos))
        var mid = Int(_bin_r_i32(data, pos))
        var w = Int(_bin_r_u64(data, pos))
        var h = Int(_bin_r_u64(data, pos))
        # An unknown model may have a different parameter stride. Never
        # interpret the next record at an assumed pinhole offset.
        if mid < COLMAP_MODEL_SIMPLE_PINHOLE or mid > COLMAP_MODEL_OPENCV:
            return List[SfmCameraIntrinsics]()
        var np = _colmap_model_num_params(mid)
        if pos + np * 8 > len(data):
            return List[SfmCameraIntrinsics]()
        var ps = List[Float64](capacity=np)
        for _ in range(np):
            ps.append(_bin_r_f64(data, pos))
        var cam = SfmCameraIntrinsics(cid, _colmap_model_name(mid), w, h)
        if mid == COLMAP_MODEL_SIMPLE_PINHOLE:
            cam.fx = Float32(ps[0]); cam.fy = cam.fx; cam.cx = Float32(ps[1]); cam.cy = Float32(ps[2])
        elif mid == COLMAP_MODEL_PINHOLE:
            cam.fx = Float32(ps[0]); cam.fy = Float32(ps[1]); cam.cx = Float32(ps[2]); cam.cy = Float32(ps[3])
        elif mid == COLMAP_MODEL_SIMPLE_RADIAL:
            cam.fx = Float32(ps[0]); cam.fy = cam.fx; cam.cx = Float32(ps[1]); cam.cy = Float32(ps[2]); cam.k1 = Float32(ps[3])
        elif mid == COLMAP_MODEL_RADIAL:
            cam.fx = Float32(ps[0]); cam.fy = cam.fx; cam.cx = Float32(ps[1]); cam.cy = Float32(ps[2]); cam.k1 = Float32(ps[3]); cam.k2 = Float32(ps[4])
        elif mid == COLMAP_MODEL_OPENCV:
            cam.fx = Float32(ps[0]); cam.fy = Float32(ps[1]); cam.cx = Float32(ps[2]); cam.cy = Float32(ps[3])
            cam.k1 = Float32(ps[4]); cam.k2 = Float32(ps[5]); cam.p1 = Float32(ps[6]); cam.p2 = Float32(ps[7])
        out.append(cam^)
    if pos != len(data) or len(out) != n_cams:
        return List[SfmCameraIntrinsics]()
    return out^


def write_colmap_images_bin(images: List[SfmBinaryImage]) -> List[UInt8]:
    """Serialize poses and 2D keypoints to binary COLMAP `images.bin` (world-to-camera pose)."""
    var out = List[UInt8]()
    _bin_w_u64(out, UInt64(len(images)))
    for i in range(len(images)):
        ref img = images[i]
        ref p = img.pose
        var q_w2c = quat_conj(quat_normalize(p.rot_c2w))
        var t_w2c = quat_rotate(q_w2c, Vec3(-p.pos_c2w.x, -p.pos_c2w.y, -p.pos_c2w.z))
        _bin_w_i32(out, Int32(p.image_id))
        _bin_w_f64(out, Float64(q_w2c.w))
        _bin_w_f64(out, Float64(q_w2c.x))
        _bin_w_f64(out, Float64(q_w2c.y))
        _bin_w_f64(out, Float64(q_w2c.z))
        _bin_w_f64(out, Float64(t_w2c.x))
        _bin_w_f64(out, Float64(t_w2c.y))
        _bin_w_f64(out, Float64(t_w2c.z))
        _bin_w_i32(out, Int32(p.camera_id))
        for b in p.name.as_bytes():
            out.append(b)
        out.append(UInt8(0))
        _bin_w_u64(out, UInt64(len(img.points2d)))
        for k in range(len(img.points2d)):
            _bin_w_f64(out, img.points2d[k].x)
            _bin_w_f64(out, img.points2d[k].y)
            _bin_w_i64(out, img.points2d[k].point3d_id)
    return out^


def parse_colmap_images_bin(data: List[UInt8]) -> List[SfmBinaryImage]:
    """Parse binary COLMAP `images.bin` including 2D keypoints and `point3D_id` associations."""
    var out = List[SfmBinaryImage]()
    if len(data) < 8:
        return out^
    var pos = 0
    var n_imgs = Int(_bin_r_u64(data, pos))
    for _ in range(n_imgs):
        if pos + 64 > len(data):
            return List[SfmBinaryImage]()
        var iid = Int(_bin_r_i32(data, pos))
        var qw = Float32(_bin_r_f64(data, pos))
        var qx = Float32(_bin_r_f64(data, pos))
        var qy = Float32(_bin_r_f64(data, pos))
        var qz = Float32(_bin_r_f64(data, pos))
        var tx = Float32(_bin_r_f64(data, pos))
        var ty = Float32(_bin_r_f64(data, pos))
        var tz = Float32(_bin_r_f64(data, pos))
        var cid = Int(_bin_r_i32(data, pos))
        var nb = List[UInt8]()
        while pos < len(data) and data[pos] != UInt8(0):
            nb.append(data[pos])
            pos += 1
        if pos >= len(data):
            return List[SfmBinaryImage]()
        pos += 1
        var name: String
        try:
            name = String(from_utf8=nb)
        except:
            name = "img_" + String(iid)
        var q_w2c = quat_normalize(Quat(qx, qy, qz, qw))
        var q_c2w = quat_conj(q_w2c)
        var pos_c2w = quat_rotate(q_c2w, Vec3(-tx, -ty, -tz))
        var bi = SfmBinaryImage(SfmImagePose(iid, cid, name, Float64(iid), pos_c2w, q_c2w, True))
        if pos + 8 > len(data):
            return List[SfmBinaryImage]()
        var n_p2 = Int(_bin_r_u64(data, pos))
        if n_p2 < 0 or n_p2 > (len(data) - pos) // 24:
            return List[SfmBinaryImage]()
        for _ in range(n_p2):
            if pos + 24 > len(data):
                return List[SfmBinaryImage]()
            var px = _bin_r_f64(data, pos)
            var py = _bin_r_f64(data, pos)
            var pid3 = _bin_r_i64(data, pos)
            bi.points2d.append(SfmPoint2D(px, py, pid3))
        out.append(bi^)
    if pos != len(data) or len(out) != n_imgs:
        return List[SfmBinaryImage]()
    return out^


def write_colmap_points3d_bin(points: List[SfmTrackedPoint3D]) -> List[UInt8]:
    """Serialize 3D points and 2D-3D `TRACK[]` observations to binary COLMAP `points3D.bin`."""
    var out = List[UInt8]()
    _bin_w_u64(out, UInt64(len(points)))
    for i in range(len(points)):
        ref tp = points[i]
        ref pt = tp.point
        _bin_w_u64(out, UInt64(pt.point_id))
        _bin_w_f64(out, Float64(pt.pos.x))
        _bin_w_f64(out, Float64(pt.pos.y))
        _bin_w_f64(out, Float64(pt.pos.z))
        out.append(UInt8(max(0, min(255, Int(pt.rgb.x * Float32(255.0) + Float32(0.5))))))
        out.append(UInt8(max(0, min(255, Int(pt.rgb.y * Float32(255.0) + Float32(0.5))))))
        out.append(UInt8(max(0, min(255, Int(pt.rgb.z * Float32(255.0) + Float32(0.5))))))
        _bin_w_f64(out, Float64(pt.error))
        _bin_w_u64(out, UInt64(len(tp.track)))
        for k in range(len(tp.track)):
            _bin_w_i32(out, Int32(tp.track[k].image_id))
            _bin_w_i32(out, Int32(tp.track[k].point2d_idx))
    return out^


def parse_colmap_points3d_bin(data: List[UInt8]) -> List[SfmTrackedPoint3D]:
    """Parse binary COLMAP `points3D.bin` preserving all 2D-3D `TRACK[]` observations."""
    var out = List[SfmTrackedPoint3D]()
    if len(data) < 8:
        return out^
    var pos = 0
    var n_pts = Int(_bin_r_u64(data, pos))
    for _ in range(n_pts):
        if pos + 51 > len(data):
            return List[SfmTrackedPoint3D]()
        var pid = Int(_bin_r_u64(data, pos))
        var x = Float32(_bin_r_f64(data, pos))
        var y = Float32(_bin_r_f64(data, pos))
        var z = Float32(_bin_r_f64(data, pos))
        var r = Float32(Int(data[pos])) / Float32(255.0)
        var g = Float32(Int(data[pos + 1])) / Float32(255.0)
        var b = Float32(Int(data[pos + 2])) / Float32(255.0)
        pos += 3
        var err = Float32(_bin_r_f64(data, pos))
        var trk_len = Int(_bin_r_u64(data, pos))
        var tp = SfmTrackedPoint3D(SfmPoint3D(pid, Vec3(x, y, z), Vec3(r, g, b), err))
        if trk_len < 0 or trk_len > (len(data) - pos) // 8:
            return List[SfmTrackedPoint3D]()
        for _ in range(trk_len):
            if pos + 8 > len(data):
                return List[SfmTrackedPoint3D]()
            var img_id = Int(_bin_r_i32(data, pos))
            var p2_idx = Int(_bin_r_i32(data, pos))
            tp.track.append(SfmTrackObs(img_id, p2_idx))
        out.append(tp^)
    if pos != len(data) or len(out) != n_pts:
        return List[SfmTrackedPoint3D]()
    return out^
