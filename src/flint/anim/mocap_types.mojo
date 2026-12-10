"""Pure animation/SOMA motion-capture data types (`flint.anim.mocap_types`).

Zero `flint.ml` or GPU dependencies: `flint.anim.*` imports shared SOMA skeleton,
clip, transform, and RGBMocap data types from here, while `flint.ml.{motionbricks,gemx,rgbmocap}`
import and re-export them.
"""

from std.math import abs, atan2, cos, floor, isfinite, isnan, max, min, sin, sqrt
from flint.core.math import Quat, Vec3

# ------------------------------------------------------------------------------------- SOMA constants

comptime GX_JOINTS: Int = 77          # native77 keypoints = SOMA joints 1..77 (Hips first)
comptime GX_BODY: Int = 76            # posed joints after Hips

comptime MOCAP_BACKEND_GEMX: Int = 0
comptime MOCAP_BACKEND_RTMPOSE_MBERT: Int = 1

comptime SOMA77_HIPS: Int = 0
comptime SOMA77_SPINE1: Int = 1
comptime SOMA77_SPINE2: Int = 2
comptime SOMA77_CHEST: Int = 3
comptime SOMA77_NECK1: Int = 4
comptime SOMA77_NECK2: Int = 5
comptime SOMA77_HEAD: Int = 6
comptime SOMA77_LEFT_SHOULDER: Int = 11
comptime SOMA77_LEFT_ARM: Int = 12
comptime SOMA77_LEFT_FOREARM: Int = 13
comptime SOMA77_LEFT_HAND: Int = 14
comptime SOMA77_RIGHT_SHOULDER: Int = 39
comptime SOMA77_RIGHT_ARM: Int = 40
comptime SOMA77_RIGHT_FOREARM: Int = 41
comptime SOMA77_RIGHT_HAND: Int = 42
comptime SOMA77_LEFT_LEG: Int = 67
comptime SOMA77_LEFT_SHIN: Int = 68
comptime SOMA77_LEFT_FOOT: Int = 69
comptime SOMA77_LEFT_TOE_BASE: Int = 70
comptime SOMA77_RIGHT_LEG: Int = 72
comptime SOMA77_RIGHT_SHIN: Int = 73
comptime SOMA77_RIGHT_FOOT: Int = 74
comptime SOMA77_RIGHT_TOE_BASE: Int = 75


def soma_joint_names() -> List[String]:
    """The 30 joints of the SOMA model, in model order."""
    return [
        "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
        "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
    ]


# ------------------------------------------------------------------------------------- math
# Warp-compatible float32 quaternion/transform math, so results match the reference runtime.


@fieldwise_init
struct MbVec3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    def __add__(self, o: Self) -> Self:
        return Self(self.x + o.x, self.y + o.y, self.z + o.z)

    def __sub__(self, o: Self) -> Self:
        return Self(self.x - o.x, self.y - o.y, self.z - o.z)

    def __mul__(self, s: Float32) -> Self:
        return Self(self.x * s, self.y * s, self.z * s)

    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> Self:
        var l = self.length()
        if l > 0:
            return self * (1.0 / l)
        return Self(0, 0, 0)


def _cross(a: MbVec3, b: MbVec3) -> MbVec3:
    return MbVec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


def _lerp3(a: MbVec3, b: MbVec3, t: Float32) -> MbVec3:
    if not isfinite(t):
        return a
    return a + (b - a) * t


@fieldwise_init
struct MbQuat(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var w: Float32

    @staticmethod
    def identity() -> Self:
        return Self(0, 0, 0, 1)

    def __mul__(self, o: Self) -> Self:
        return Self(
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
        )

    def inverse(self) -> Self:
        return Self(-self.x, -self.y, -self.z, self.w)

    def normalized(self) -> Self:
        var l = sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)
        if l > 0:
            var s = 1.0 / l
            return Self(self.x * s, self.y * s, self.z * s, self.w * s)
        return Self(0, 0, 0, 0)

    def rotate(self, v: MbVec3) -> MbVec3:
        var u = MbVec3(self.x, self.y, self.z)
        var c = _cross(u, v)
        return v * (2.0 * self.w * self.w - 1.0) + c * (2.0 * self.w) + u * (2.0 * (u.x * v.x + u.y * v.y + u.z * v.z))

    def rotate_inv(self, v: MbVec3) -> MbVec3:
        return self.inverse().rotate(v)


def quat_axis_angle(axis: MbVec3, angle: Float32) -> MbQuat:
    var s = sin(angle * 0.5)
    var n = axis.normalized()
    return MbQuat(n.x * s, n.y * s, n.z * s, cos(angle * 0.5))


def _mb_quat_finite(q: MbQuat) -> Bool:
    return isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)


def quat_slerp(q0: MbQuat, q1: MbQuat, t: Float32) -> MbQuat:
    """Warp's quat_slerp: q0 * exp(t * log(q0^-1 q1)), the short way round."""
    var sq0 = q0.normalized() if _mb_quat_finite(q0) else MbQuat.identity()
    if sq0.x == 0 and sq0.y == 0 and sq0.z == 0 and sq0.w == 0:
        sq0 = MbQuat.identity()
    var sq1 = q1.normalized() if _mb_quat_finite(q1) else sq0
    if sq1.x == 0 and sq1.y == 0 and sq1.z == 0 and sq1.w == 0:
        sq1 = sq0
    if not isfinite(t):
        return sq0
    var d = sq0.inverse() * sq1
    var v = MbVec3(d.x, d.y, d.z)
    var axis = v.normalized()
    if d.w < 0:
        axis = axis * -1.0
    var angle = 2.0 * atan2(v.length(), abs(d.w))
    var res = (sq0 * quat_axis_angle(axis, t * angle)).normalized()
    if not _mb_quat_finite(res) or (res.x == 0 and res.y == 0 and res.z == 0 and res.w == 0):
        return sq0
    return res


def quat_from_basis(x: MbVec3, y: MbVec3, z: MbVec3) -> MbQuat:
    """Warp's quat_from_matrix for the matrix with columns x, y, z."""
    var m00 = x.x
    var m10 = x.y
    var m20 = x.z
    var m01 = y.x
    var m11 = y.y
    var m21 = y.z
    var m02 = z.x
    var m12 = z.y
    var m22 = z.z
    var tr = m00 + m11 + m22
    var qx: Float32
    var qy: Float32
    var qz: Float32
    var qw: Float32
    if tr >= 0:
        var h = sqrt(tr + 1.0)
        qw = 0.5 * h
        h = 0.5 / h
        qx = (m21 - m12) * h
        qy = (m02 - m20) * h
        qz = (m10 - m01) * h
    else:
        var md = 0
        if m11 > m00:
            md = 1
        if m22 > (m11 if md == 1 else m00):
            md = 2
        if md == 0:
            var h = sqrt((m00 - (m11 + m22)) + 1.0)
            qx = 0.5 * h
            h = 0.5 / h
            qy = (m01 + m10) * h
            qz = (m20 + m02) * h
            qw = (m21 - m12) * h
        elif md == 1:
            var h = sqrt((m11 - (m22 + m00)) + 1.0)
            qy = 0.5 * h
            h = 0.5 / h
            qz = (m12 + m21) * h
            qx = (m01 + m10) * h
            qw = (m02 - m20) * h
        else:
            var h = sqrt((m22 - (m00 + m11)) + 1.0)
            qz = 0.5 * h
            h = 0.5 / h
            qx = (m20 + m02) * h
            qy = (m12 + m21) * h
            qw = (m10 - m01) * h
    return MbQuat(qx, qy, qz, qw).normalized()


@fieldwise_init
struct MbXform(Copyable, ImplicitlyCopyable, Movable):
    """A rigid transform: rotate by q, then translate by p."""
    var p: MbVec3
    var q: MbQuat

    @staticmethod
    def identity() -> Self:
        return Self(MbVec3(0, 0, 0), MbQuat.identity())

    def __mul__(self, o: Self) -> Self:
        return Self(self.p + self.q.rotate(o.p), self.q * o.q)

    def inverse(self) -> Self:
        var qi = self.q.inverse()
        return Self(qi.rotate(self.p) * -1.0, qi)


def blend_xform(a: MbXform, b: MbXform, t: Float32) -> MbXform:
    return MbXform(_lerp3(a.p, b.p, t), quat_slerp(a.q, b.q, t))


# --------------------------------------------------------------------------------- skeleton & clip


struct MbSkeleton(Copyable, Movable):
    var names: List[String]
    var parents: List[Int]
    var reference: List[MbXform]

    def __init__(out self):
        self.names = List[String]()
        self.parents = List[Int]()
        self.reference = List[MbXform]()

    def num_joints(self) -> Int:
        return len(self.names)

    def joint_index(self, name: String) -> Int:
        for k in range(len(self.names)):
            if self.names[k] == name:
                return k
        return -1


def world_pose(skel: MbSkeleton, local: List[MbXform], root: MbXform) -> List[MbXform]:
    """World transforms of one pose (parents precede their children)."""
    var out = List[MbXform](capacity=len(local))
    for j in range(len(local)):
        var p = skel.parents[j] if j < len(skel.parents) else -1
        var parent_xf = root if (p < 0 or p >= len(out)) else out[p]
        out.append(parent_xf * local[j])
    return out^


struct MbClip(Copyable, Movable):
    """An animation clip: local transforms per frame, at `sample_rate` Hz, plus optional contact flags."""
    var skeleton: MbSkeleton
    var sample_rate: Float32
    var frames: List[List[MbXform]]
    var left_foot_contacts: List[Bool]
    var right_foot_contacts: List[Bool]
    var left_hand_contacts: List[Bool]
    var right_hand_contacts: List[Bool]

    def __init__(out self):
        self.skeleton = MbSkeleton()
        self.sample_rate = 30
        self.frames = List[List[MbXform]]()
        self.left_foot_contacts = List[Bool]()
        self.right_foot_contacts = List[Bool]()
        self.left_hand_contacts = List[Bool]()
        self.right_hand_contacts = List[Bool]()

    def num_frames(self) -> Int:
        return len(self.frames)

    def has_contact_flags(self) -> Bool:
        var nf = len(self.frames)
        return nf > 0 and (
            len(self.left_foot_contacts) == nf
            or len(self.right_foot_contacts) == nf
            or len(self.left_hand_contacts) == nf
            or len(self.right_hand_contacts) == nf
        )

    def duration(self) -> Float32:
        if len(self.frames) <= 1 or not isfinite(self.sample_rate) or self.sample_rate <= 0.0:
            return Float32(0)
        return Float32(len(self.frames) - 1) / self.sample_rate

    def sample(self, time: Float32, root_offset: MbXform = MbXform.identity()) -> List[MbXform]:
        """The pose at `time` (clamped), blending the two nearest frames; root moved by root_offset."""
        var nj = self.skeleton.num_joints()
        if len(self.frames) == 0:
            var ref_out = List[MbXform](capacity=nj)
            for j in range(nj):
                var x = self.skeleton.reference[j] if j < len(self.skeleton.reference) else MbXform.identity()
                if j == 0:
                    x = root_offset * x
                ref_out.append(x)
            return ref_out^
        var last = len(self.frames) - 1
        var sr = self.sample_rate if (isfinite(self.sample_rate) and self.sample_rate > 0.0) else Float32(0.0)
        var fr: Float32 = 0.0
        if not isnan(time) and time > Float32(0.0):
            if not isfinite(time):
                fr = Float32(last)
            else:
                fr = time * sr
                if not isfinite(fr) or fr >= Float32(last):
                    fr = Float32(last)
        var f = min(max(Int(floor(fr)), 0), last)
        var blend: Float32 = 0
        if f < last:
            blend = min(max(fr - Float32(f), Float32(0)), Float32(1))
        var g = min(f + 1, last)
        var n_f = len(self.frames[f])
        var n_g = len(self.frames[g])
        var out = List[MbXform](capacity=nj)
        for j in range(nj):
            var xf = self.frames[f][j] if j < n_f else (self.skeleton.reference[j] if j < len(self.skeleton.reference) else MbXform.identity())
            var xg = self.frames[g][j] if j < n_g else (self.skeleton.reference[j] if j < len(self.skeleton.reference) else MbXform.identity())
            var x = blend_xform(xf, xg, blend)
            if j == 0:
                x = root_offset * x
            out.append(x)
        return out^


def validate_take(clip: MbClip) raises:
    """Validates a SOMA-30 BVH take (finite transforms, valid hierarchy, static offsets outside Hips)."""
    ref sk = clip.skeleton
    if clip.num_frames() < 2 or sk.num_joints() != 30 or sk.names[0] != "Hips":
        raise Error("Expected a SOMA30 BVH with at least two frames")
    if not isfinite(clip.sample_rate) or clip.sample_rate <= 0:
        raise Error("Invalid take sample rate")
    if len(sk.parents) != 30 or len(sk.reference) != 30 or sk.parents[0] != -1:
        raise Error("Incomplete SOMA skeleton")
    for name in soma_joint_names():
        if sk.joint_index(name) < 0:
            raise Error("Missing SOMA joint " + name)
    for j in range(1, sk.num_joints()):
        if sk.parents[j] < 0 or sk.parents[j] >= j:
            raise Error("Invalid joint hierarchy")
    for frame in clip.frames:
        if len(frame) != sk.num_joints():
            raise Error("Incomplete SOMA pose")
        for j in range(len(frame)):
            var t = frame[j]
            if not isfinite(
                t.q.x + t.q.y + t.q.z + t.q.w + t.p.x + t.p.y + t.p.z
            ):
                raise Error("Take contains a non-finite transform")
            if j > 0 and (t.p - sk.reference[j].p).length() > 0.00001:
                raise Error("Take has animated joint offsets outside Hips")


# ------------------------------------------------------------------------------------- SOMA-78 tables


def soma78_parents() -> List[Int]:
    """Parent of each of `soma78_joint_names()` (-1 for Root)."""
    return [-1, 0, 1, 2, 3, 4, 5, 6, 7, 7, 7, 7, 4, 12, 13, 14, 15, 16, 17, 18, 15, 20, 21, 22, 23, 15, 25, 26, 27, 28, 15, 30, 31, 32, 33, 15, 35, 36, 37, 38, 4, 40, 41, 42, 43, 44, 45, 46, 43, 48, 49, 50, 51, 43, 53, 54, 55, 56, 43, 58, 59, 60, 61, 43, 63, 64, 65, 66, 1, 68, 69, 70, 71, 1, 73, 74, 75, 76]


def soma78_joint_names() -> List[String]:
    """The 78 SOMA joints: Root, Hips, then the 76 posed joints in GEM-X `body_pose` order."""
    return [
        "Root", "Hips", "Spine1", "Spine2", "Chest", "Neck1",
        "Neck2", "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumb1", "LeftHandThumb2",
        "LeftHandThumb3", "LeftHandThumbEnd", "LeftHandIndex1", "LeftHandIndex2", "LeftHandIndex3", "LeftHandIndex4",
        "LeftHandIndexEnd", "LeftHandMiddle1", "LeftHandMiddle2", "LeftHandMiddle3", "LeftHandMiddle4", "LeftHandMiddleEnd",
        "LeftHandRing1", "LeftHandRing2", "LeftHandRing3", "LeftHandRing4", "LeftHandRingEnd", "LeftHandPinky1",
        "LeftHandPinky2", "LeftHandPinky3", "LeftHandPinky4", "LeftHandPinkyEnd", "RightShoulder", "RightArm",
        "RightForeArm", "RightHand", "RightHandThumb1", "RightHandThumb2", "RightHandThumb3", "RightHandThumbEnd",
        "RightHandIndex1", "RightHandIndex2", "RightHandIndex3", "RightHandIndex4", "RightHandIndexEnd", "RightHandMiddle1",
        "RightHandMiddle2", "RightHandMiddle3", "RightHandMiddle4", "RightHandMiddleEnd", "RightHandRing1", "RightHandRing2",
        "RightHandRing3", "RightHandRing4", "RightHandRingEnd", "RightHandPinky1", "RightHandPinky2", "RightHandPinky3",
        "RightHandPinky4", "RightHandPinkyEnd", "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase",
        "LeftToeEnd", "RightLeg", "RightShin", "RightFoot", "RightToeBase", "RightToeEnd",
    ]


def soma78_t_pose_orient() -> List[Float32]:
    """The SOMA-X v0.2.0 T-pose world orientation of each joint as a quaternion (x, y, z, w):
    `t_pose_world__v0.2.0` of SOMA-X `SOMA_neutral.npz` (Apache-2.0, see licenses/soma-x-LICENSE.txt)."""
    var q: List[Float32] = [
        0.0, 0.0, 0.0, 1.0,  # Root
        0.496573097, 0.503403575, 0.496573096, 0.503403576,  # Hips
        0.494499245, 0.505440893, 0.494499245, 0.505440893,  # Spine1
        0.47935829, 0.519822691, 0.47935829, 0.519822691,  # Spine2
        0.49911489, 0.500883545, 0.49911489, 0.500883546,  # Chest
        0.568820436, 0.420051558, 0.568820436, 0.420051559,  # Neck1
        0.568820442, 0.42005155, 0.568820442, 0.42005155,  # Neck2
        0.467083105, 0.530879811, 0.467083104, 0.530879811,  # Head
        0.467083105, 0.530879811, 0.467083104, 0.530879811,  # HeadEnd
        0.469715691, 0.528551943, 0.469715705, 0.528551955,  # Jaw
        0.533350203, 0.498629082, 0.499143971, 0.466649649,  # LeftEye
        0.499143947, 0.466649651, 0.53335023, 0.498629076,  # RightEye
        0.696101645, 0.12426786, -0.124267859, 0.696101643,  # LeftShoulder
        0.707106782, 1.62442989e-09, -1.62061972e-09, 0.70710678,  # LeftArm
        0.707106782, 1.62442989e-09, -1.62061972e-09, 0.70710678,  # LeftForeArm
        0.764435718, -0.000130036235, 0.000291513155, 0.644699877,  # LeftHand
        0.945194553, -0.232387034, 0.140145664, 0.181556371,  # LeftHandThumb1
        1.0, 1.15173009e-08, -1.07839444e-08, -3.77634755e-17,  # LeftHandThumb2
        1.0, 1.15173009e-08, -1.07839444e-08, -3.77634755e-17,  # LeftHandThumb3
        1.0, 1.15173009e-08, -1.07839444e-08, -3.77634755e-17,  # LeftHandThumbEnd
        0.756369064, -0.00856905501, 0.011466998, 0.65398847,  # LeftHandIndex1
        0.707106781, 1.45869058e-09, -1.13114537e-09, 0.707106781,  # LeftHandIndex2
        0.707106781, 1.45869058e-09, -1.13114537e-09, 0.707106781,  # LeftHandIndex3
        0.707106781, 1.45869058e-09, -1.13114537e-09, 0.707106781,  # LeftHandIndex4
        0.707106781, 1.45869058e-09, -1.13114537e-09, 0.707106781,  # LeftHandIndexEnd
        0.742223731, 0.0379297938, -0.0732773763, 0.665053148,  # LeftHandMiddle1
        0.707106781, 4.20371932e-09, -2.88663028e-09, 0.707106781,  # LeftHandMiddle2
        0.707106781, 4.20371932e-09, -2.88663028e-09, 0.707106781,  # LeftHandMiddle3
        0.707106781, 4.20371932e-09, -2.88663028e-09, 0.707106781,  # LeftHandMiddle4
        0.707106781, 4.20371932e-09, -2.88663028e-09, 0.707106781,  # LeftHandMiddleEnd
        0.732729216, 0.0473016673, -0.11182827, 0.669600543,  # LeftHandRing1
        0.707106784, 2.38795973e-09, -2.40942544e-09, 0.707106779,  # LeftHandRing2
        0.707106784, 2.38795973e-09, -2.40942544e-09, 0.707106779,  # LeftHandRing3
        0.707106784, 2.38795973e-09, -2.40942544e-09, 0.707106779,  # LeftHandRing4
        0.707106784, 2.38795973e-09, -2.40942544e-09, 0.707106779,  # LeftHandRingEnd
        0.700757075, 0.0260387369, -0.202007456, 0.683706438,  # LeftHandPinky1
        0.707106782, -5.22238783e-09, 5.05772154e-09, 0.70710678,  # LeftHandPinky2
        0.707106782, -5.22238783e-09, 5.05772154e-09, 0.70710678,  # LeftHandPinky3
        0.707106782, -5.22238783e-09, 5.05772154e-09, 0.70710678,  # LeftHandPinky4
        0.707106782, -5.22238783e-09, 5.05772154e-09, 0.70710678,  # LeftHandPinkyEnd
        -0.696101643, -0.124267859, -0.12426786, 0.696101645,  # RightShoulder
        -0.70710678, -1.63732405e-09, -1.60772556e-09, 0.707106782,  # RightArm
        -0.70710678, -1.63732405e-09, -1.60772556e-09, 0.707106782,  # RightForeArm
        -0.644699877, 0.000291513139, 0.000130036254, 0.764435718,  # RightHand
        -0.181544221, 0.140132746, 0.232381774, 0.945200096,  # RightHandThumb1
        -7.83733941e-10, 1.15677382e-08, 2.0386881e-09, 1.0,  # RightHandThumb2
        -7.83733941e-10, 1.15677382e-08, 2.0386881e-09, 1.0,  # RightHandThumb3
        -7.83733941e-10, 1.15677382e-08, 2.0386881e-09, 1.0,  # RightHandThumbEnd
        -0.653971564, 0.0115086693, 0.00855739896, 0.75638318,  # RightHandIndex1
        -0.707106779, -1.73970012e-09, -1.57679206e-09, 0.707106784,  # RightHandIndex2
        -0.707106779, -1.73970012e-09, -1.57679206e-09, 0.707106784,  # RightHandIndex3
        -0.707106779, -1.73970012e-09, -1.57679206e-09, 0.707106784,  # RightHandIndex4
        -0.707106779, -1.73970012e-09, -1.57679206e-09, 0.707106784,  # RightHandIndexEnd
        -0.665054038, -0.0732731994, -0.0379292893, 0.742223372,  # RightHandMiddle1
        -0.70710678, -2.21045369e-10, -1.61673038e-09, 0.707106782,  # RightHandMiddle2
        -0.70710678, -2.21045369e-10, -1.61673038e-09, 0.707106782,  # RightHandMiddle3
        -0.70710678, -2.21045369e-10, -1.61673038e-09, 0.707106782,  # RightHandMiddle4
        -0.70710678, -2.21045369e-10, -1.61673038e-09, 0.707106782,  # RightHandMiddleEnd
        -0.669600923, -0.111824161, -0.0473028122, 0.732729422,  # RightHandRing1
        -0.707106781, 8.23180634e-10, 3.4573588e-09, 0.707106781,  # RightHandRing2
        -0.707106781, 8.23180634e-10, 3.4573588e-09, 0.707106781,  # RightHandRing3
        -0.707106781, 8.23180634e-10, 3.4573588e-09, 0.707106781,  # RightHandRing4
        -0.707106781, 8.23180634e-10, 3.4573588e-09, 0.707106781,  # RightHandRingEnd
        -0.683707784, -0.202002444, -0.0260354008, 0.700757331,  # RightHandPinky1
        -0.707106778, 3.19066174e-09, 3.30281311e-09, 0.707106784,  # RightHandPinky2
        -0.707106778, 3.19066174e-09, 3.30281311e-09, 0.707106784,  # RightHandPinky3
        -0.707106778, 3.19066174e-09, 3.30281311e-09, 0.707106784,  # RightHandPinky4
        -0.707106778, 3.19066174e-09, 3.30281311e-09, 0.707106784,  # RightHandPinkyEnd
        0.5, -0.5, 0.5, -0.5,  # LeftLeg
        0.5, -0.5, 0.5, -0.5,  # LeftShin
        0.695349988, -0.128407142, 0.695349988, -0.128407142,  # LeftFoot
        0.699539475, -0.0995340785, 0.700572044, -0.0996809977,  # LeftToeBase
        0.700381425, -0.0934257245, 0.70141524, -0.0935636454,  # LeftToeEnd
        0.5, 0.5, 0.5, 0.5,  # RightLeg
        0.5, 0.5, 0.5, 0.5,  # RightShin
        0.128407142, 0.695349988, 0.128407142, 0.695349988,  # RightFoot
        0.0996821725, 0.700572103, 0.0995351877, 0.699539091,  # RightToeBase
        0.093564815, 0.701415306, 0.0934268504, 0.700381051,  # RightToeEnd
    ]
    return q^


def soma77_t_pose_offsets() -> List[Float32]:
    """Bone offsets of the neutral SOMA-X body (identity 0, metres) for joints 1..77 (Hips first):
    each joint's rest position relative to its parent in the parent's T-pose frame. Hips is placed
    so the toes touch y = 0. Computed with the SOMA-X model (Apache-2.0)."""
    var o: List[Float32] = [
        0.0, 0.947508641, 0.0,  # Hips
        0.052145424, 0.000796801434, -9.04733351e-06,  # Spine1
        0.0731782303, -2.01749776e-09, -4.52980329e-11,  # Spine2
        0.0719098993, -0.000659802749, 1.5253475e-10,  # Chest
        0.255282275, -0.00487956666, -0.000116642511,  # Neck1
        0.0723667345, -2.35499389e-08, -5.89612607e-10,  # Neck2
        0.0628340572, -2.77572187e-08, -5.57599195e-10,  # Head
        0.163160843, -0.00161318807, 7.23385065e-06,  # HeadEnd
        0.000698110293, 0.0310077907, 6.20008224e-06,  # Jaw
        0.0401685353, 0.0828401392, 0.0308850048,  # LeftEye
        0.0401709138, 0.0828173986, -0.0309425226,  # RightEye
        0.223737593, 0.0513690347, 0.0177874251,  # LeftShoulder
        0.159192965, -4.38787336e-08, -2.38138704e-07,  # LeftArm
        0.272817864, -3.93295747e-08, -5.96046446e-08,  # LeftForeArm
        0.249137715, -7.0975965e-08, 3.25060528e-16,  # LeftHand
        0.0174550949, 0.0325238859, 0.00830376859,  # LeftHandThumb1
        0.039765305, 2.42807069e-08, 5.00762262e-08,  # LeftHandThumb2
        0.0271279796, 6.01540664e-08, -6.05169587e-08,  # LeftHandThumb3
        0.0302412492, 6.02171194e-08, -6.06216581e-08,  # LeftHandThumbEnd
        0.0279480044, 0.0219366934, 0.000830872189,  # LeftHandIndex1
        0.059833246, -1.09766873e-09, 8.67636232e-09,  # LeftHandIndex2
        0.0358532624, -3.26743915e-08, 3.97779901e-11,  # LeftHandIndex3
        0.0214259003, -1.9093191e-09, 1.19233061e-07,  # LeftHandIndex4
        0.0262959568, -2.85125011e-09, 5.96338191e-08,  # LeftHandIndexEnd
        0.0276231647, 0.00804135569, -0.00411462555,  # LeftHandMiddle1
        0.0569580012, 2.42307586e-08, -1.04115231e-07,  # LeftHandMiddle2
        0.0442451212, -9.07871765e-10, 1.55921361e-10,  # LeftHandMiddle3
        0.0282735808, 2.9481121e-08, 5.97042786e-08,  # LeftHandMiddle4
        0.0235348926, 6.0112509e-08, 5.96875796e-08,  # LeftHandMiddleEnd
        0.0247269153, -0.00454748122, 0.00137770081,  # LeftHandRing1
        0.0536861626, -4.79146355e-08, 1.19303284e-08,  # LeftHandRing2
        0.043351233, -3.48599714e-09, 1.19212801e-07,  # LeftHandRing3
        0.026283741, -1.71756347e-09, -5.9602516e-08,  # LeftHandRing4
        0.0195578337, 2.80476335e-08, 1.58384037e-12,  # LeftHandRingEnd
        0.0230322692, -0.0177510321, 0.00505174589,  # LeftHandPinky1
        0.0484214421, -1.04044384e-08, 1.06178754e-08,  # LeftHandPinky2
        0.0303350055, -3.27967057e-10, 5.97658211e-08,  # LeftHandPinky3
        0.0168532113, -2.99845294e-08, -5.95151e-08,  # LeftHandPinky4
        0.0202501988, 2.95833854e-08, 1.07593491e-10,  # LeftHandPinkyEnd
        0.223712202, 0.0509898122, -0.0191670766,  # RightShoulder
        -0.159190419, 3.76280214e-08, -2.79870672e-10,  # RightArm
        -0.273908167, 9.52810757e-09, -1.76562586e-16,  # RightForeArm
        -0.248276636, 1.13706446e-08, -5.96046449e-08,  # RightHand
        -0.0174561088, -0.0325244776, -0.00830279066,  # RightHandThumb1
        -0.0397605647, 5.87026466e-08, -5.69041441e-08,  # RightHandThumb2
        -0.0271303041, -5.94520068e-08, -4.64178456e-10,  # RightHandThumb3
        -0.0302383286, 1.701241e-10, -5.17355074e-10,  # RightHandThumbEnd
        -0.0279512202, -0.0219344293, -0.000836491118,  # RightHandIndex1
        -0.0598387682, -2.85151963e-08, -1.23382165e-07,  # RightHandIndex2
        -0.0358499885, 3.25797476e-08, 1.19211313e-07,  # RightHandIndex3
        -0.0214251876, -2.79495658e-08, -5.96034355e-08,  # RightHandIndex4
        -0.0263006091, -5.77541362e-08, 5.96061292e-08,  # RightHandIndexEnd
        -0.0276245357, -0.00804165069, 0.00411428274,  # RightHandMiddle1
        -0.0569632524, -1.44421741e-08, -6.07047645e-09,  # RightHandMiddle2
        -0.0442454219, 1.32068092e-09, 5.93489343e-08,  # RightHandMiddle3
        -0.0282719135, 3.03873436e-08, -5.97680326e-08,  # RightHandMiddle4
        -0.0235390663, -2.88332084e-10, -5.97406802e-08,  # RightHandMiddleEnd
        -0.0247280487, 0.00454709605, -0.00137518597,  # RightHandRing1
        -0.0536897996, 2.07544932e-08, 1.11248015e-07,  # RightHandRing2
        -0.0433519483, -2.5253715e-08, 6.09266737e-10,  # RightHandRing3
        -0.0262816548, -2.744055e-08, 3.69361391e-10,  # RightHandRing4
        -0.0195600986, 2.23412014e-09, 2.74896986e-10,  # RightHandRingEnd
        -0.0230353691, 0.0177500946, -0.00505209999,  # RightHandPinky1
        -0.0484177505, -1.73146502e-08, 1.08320274e-08,  # RightHandPinky2
        -0.0303400141, 9.85731405e-11, -5.97726105e-08,  # RightHandPinky3
        -0.0168551197, -2.97475641e-08, -9.3311767e-11,  # RightHandPinky4
        -0.0202481735, -2.97365401e-08, -1.12096091e-10,  # RightHandPinkyEnd
        -0.0811483295, 0.0211730585, 0.112629876,  # LeftLeg
        0.40759141, 7.35581188e-09, -1.47704438e-08,  # LeftShin
        0.394938022, 1.85346248e-08, 1.26659351e-10,  # LeftFoot
        0.135499649, -1.34529077e-08, 1.60747805e-11,  # LeftToeBase
        0.0598681318, -0.0010450046, 2.61692226e-09,  # LeftToeEnd
        -0.081180578, 0.0206008777, -0.112656236,  # RightLeg
        -0.407592684, 9.47690175e-11, 1.30717788e-10,  # RightShin
        -0.394935012, -2.97104964e-08, 1.26658385e-10,  # RightFoot
        -0.135499642, 1.07919207e-08, 1.60747805e-11,  # RightToeBase
        -0.0598687517, 0.00104500888, -3.24364203e-08,  # RightToeEnd
    ]
    return o^


def soma77_skeleton() -> MbSkeleton:
    """The neutral SOMA-X skeleton with Hips as joint 0 (77 joints, metres, y up), in the
    T-pose-oriented joint frames MotionBricks' SOMA BVH files use: all-identity local rotations
    are not a pose, `gemx_clip` of a rest prediction is the T-pose."""
    var names = soma78_joint_names()
    var parents = soma78_parents()
    var off = soma77_t_pose_offsets()
    var sk = MbSkeleton()
    for s in range(1, 78):
        sk.names.append(names[s])
        sk.parents.append(parents[s] - 1)
        var x = MbXform.identity()
        x.p = MbVec3(off[3 * (s - 1)], off[3 * (s - 1) + 1], off[3 * (s - 1) + 2])
        sk.reference.append(x)
    return sk^


# ------------------------------------------------------------------------------------- RGBMocap take data model


@fieldwise_init
struct MocapBackendInfo(Copyable, Movable):
    """Metadata and local weight availability for a commercial-safe RGBMocap backend."""
    var id: Int
    var name: String
    var license_summary: String
    var commercial_safe: Bool
    var cache_subdir: String
    var required_files: List[String]
    var weights_present: Bool
    var status_detail: String
    var runner_available: Bool

    def __init__(out self):
        self.id = MOCAP_BACKEND_GEMX
        self.name = String()
        self.license_summary = String()
        self.commercial_safe = True
        self.cache_subdir = String()
        self.required_files = List[String]()
        self.weights_present = False
        self.status_detail = String()
        self.runner_available = True


@fieldwise_init
struct MocapBBox(Copyable, ImplicitlyCopyable, Movable):
    """Axis-aligned 2D person bounding box in image pixel coordinates."""
    var x0: Float32
    var y0: Float32
    var x1: Float32
    var y1: Float32
    var confidence: Float32

    def __init__(out self):
        self.x0 = 0.0
        self.y0 = 0.0
        self.x1 = 0.0
        self.y1 = 0.0
        self.confidence = 0.0

    def width(self) -> Float32:
        return max(Float32(0.0), self.x1 - self.x0)

    def height(self) -> Float32:
        return max(Float32(0.0), self.y1 - self.y0)

    def area(self) -> Float32:
        return self.width() * self.height()

    def center_x(self) -> Float32:
        return (self.x0 + self.x1) * Float32(0.5)

    def center_y(self) -> Float32:
        return (self.y0 + self.y1) * Float32(0.5)


@fieldwise_init
struct MocapTrack(Copyable, Movable):
    """A tracked person identity across video frames."""
    var track_id: Int
    var frames: List[Int]
    var boxes: List[MocapBBox]
    var mean_confidence: Float32
    var active: Bool

    def __init__(out self, track_id: Int = 1):
        self.track_id = track_id
        self.frames = List[Int]()
        self.boxes = List[MocapBBox]()
        self.mean_confidence = 0.0
        self.active = False

    def length(self) -> Int:
        return len(self.frames)

    def label(self) -> String:
        return "Person #" + String(self.track_id)


@fieldwise_init
struct MocapCameraPose(Copyable, ImplicitlyCopyable, Movable):
    """Per-frame world-space camera pose and intrinsics for 3D frustum visualization."""
    var pos: Vec3
    var forward: Vec3
    var up: Vec3
    var fov_y_deg: Float32
    var aspect: Float32

    def __init__(out self):
        self.pos = Vec3(0.0, 1.45, 3.6)
        self.forward = Vec3(0.0, -0.08, -1.0).normalized()
        self.up = Vec3(0.0, 1.0, 0.0)
        self.fov_y_deg = 45.0
        self.aspect = Float32(16.0) / Float32(9.0)


@fieldwise_init
struct MocapFrame(Copyable, Movable):
    """One captured 3D skeleton frame (world positions + local joint rotations + contacts)."""
    var frame_idx: Int
    var timestamp_sec: Float32
    var root_pos: Vec3
    var joint_positions: List[Vec3]
    var joint_rotations: List[Quat]
    var joint_confidences: List[Float32]
    var mean_confidence: Float32
    var left_foot_contact: Bool
    var right_foot_contact: Bool
    var left_palm_contact: Bool
    var right_palm_contact: Bool
    var camera: MocapCameraPose

    def __init__(out self, frame_idx: Int = 0, timestamp_sec: Float32 = 0.0):
        self.frame_idx = frame_idx
        self.timestamp_sec = timestamp_sec
        self.root_pos = Vec3()
        self.joint_positions = List[Vec3]()
        self.joint_rotations = List[Quat]()
        self.joint_confidences = List[Float32]()
        self.mean_confidence = 1.0
        self.left_foot_contact = False
        self.right_foot_contact = False
        self.left_palm_contact = False
        self.right_palm_contact = False
        self.camera = MocapCameraPose()


@fieldwise_init
struct MocapTake(Copyable, Movable):
    """Complete monocular RGB motion capture take ready for cleanup, preview, and export."""
    var name: String
    var backend_id: Int
    var fps: Float32
    var source_path: String
    var joint_names: List[String]
    var parent_indices: List[Int]
    var frames: List[MocapFrame]
    var tracks: List[MocapTrack]
    var selected_track_id: Int
    var foot_slide_before_cm: Float32
    var foot_slide_after_cm: Float32

    def __init__(out self):
        self.name = String()
        self.backend_id = MOCAP_BACKEND_GEMX
        self.fps = 30.0
        self.source_path = String()
        self.joint_names = List[String]()
        self.parent_indices = List[Int]()
        self.frames = List[MocapFrame]()
        self.tracks = List[MocapTrack]()
        self.selected_track_id = 1
        self.foot_slide_before_cm = 0.0
        self.foot_slide_after_cm = 0.0

    def num_frames(self) -> Int:
        return len(self.frames)

    def num_joints(self) -> Int:
        return len(self.joint_names)

    def duration_sec(self) -> Float32:
        if len(self.frames) <= 1 or self.fps <= Float32(0.0):
            return Float32(0.0)
        return Float32(len(self.frames) - 1) / self.fps

    def find_joint(self, name: String) -> Int:
        for i in range(len(self.joint_names)):
            if self.joint_names[i] == name:
                return i
        return -1
