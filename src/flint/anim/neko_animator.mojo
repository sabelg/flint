"""Pure-Mojo 1.3 Neko-Animator Core: 6-ecosystem auto-rig, analytic 2-bone IK with anti-flip hints,
timeline pins/easing/prop handoffs, tween/over-fade/mirror tools, 18-pt OpenPose fitter,
binary glTF 2.0 (.glb) animation baker, foot-slide audit, and character-POV MCP agent session.
"""

from std.collections import List
from std.math import abs, acos, cos, floor, isfinite, sin, sqrt
from std.memory import bitcast
from flint.core.json import JsonDocument, parse_json
from flint.core.json_write import json_quote
from flint.platform.os import file_size, make_dirs, parent_directory, remove_file, write_bytes

comptime NEKO_PI: Float64 = 3.14159265358979323846
comptime NEKO_DEG2RAD: Float64 = NEKO_PI / 180.0
comptime NEKO_RAD2DEG: Float64 = 180.0 / NEKO_PI
comptime GLB_MAGIC: UInt32 = 0x46546C67
comptime GLB_VERSION: UInt32 = 2
comptime GLB_CHUNK_JSON: UInt32 = 0x4E4F534A
comptime GLB_CHUNK_BIN: UInt32 = 0x004E4942


# =============================================================================
# 1. Math Primitives (Vec3n, Quatn, RigidTransform)
# =============================================================================


@fieldwise_init
struct Vec3n(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0

    def __add__(self, other: Vec3n) -> Vec3n:
        return Vec3n(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vec3n) -> Vec3n:
        return Vec3n(self.x - other.x, self.y - other.y, self.z - other.z)

    def __mul__(self, s: Float64) -> Vec3n:
        return Vec3n(self.x * s, self.y * s, self.z * s)

    def __neg__(self) -> Vec3n:
        return Vec3n(-self.x, -self.y, -self.z)

    def neg(self) -> Vec3n:
        return Vec3n(-self.x, -self.y, -self.z)

    def dot(self, other: Vec3n) -> Float64:
        return self.x * other.x + self.y * other.y + self.z * other.z

    def cross(self, other: Vec3n) -> Vec3n:
        return Vec3n(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )

    def len_sq(self) -> Float64:
        return self.x * self.x + self.y * self.y + self.z * self.z

    def length(self) -> Float64:
        return sqrt(self.len_sq())

    def normalized(self) -> Vec3n:
        var l = self.length()
        if l < 1e-12:
            return Vec3n(0.0, 0.0, 0.0)
        var inv = 1.0 / l
        return Vec3n(self.x * inv, self.y * inv, self.z * inv)

    def dist(self, other: Vec3n) -> Float64:
        return (self - other).length()

    def lerp(self, other: Vec3n, t: Float64) -> Vec3n:
        return Vec3n(
            self.x + (other.x - self.x) * t,
            self.y + (other.y - self.y) * t,
            self.z + (other.z - self.z) * t,
        )

    def is_finite(self) -> Bool:
        return isfinite(self.x) and isfinite(self.y) and isfinite(self.z)


def _clamp_f64(v: Float64, lo: Float64, hi: Float64) -> Float64:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@fieldwise_init
struct Quatn(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var w: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.w = 1.0

    @staticmethod
    def identity() -> Quatn:
        return Quatn(0.0, 0.0, 0.0, 1.0)

    def dot(self, other: Quatn) -> Float64:
        return self.x * other.x + self.y * other.y + self.z * other.z + self.w * other.w

    def length(self) -> Float64:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w)

    def normalized(self) -> Quatn:
        var l = self.length()
        if l < 1e-12:
            return Quatn(0.0, 0.0, 0.0, 1.0)
        var inv = 1.0 / l
        return Quatn(self.x * inv, self.y * inv, self.z * inv, self.w * inv)

    def conj(self) -> Quatn:
        return Quatn(-self.x, -self.y, -self.z, self.w)

    def neg(self) -> Quatn:
        return Quatn(-self.x, -self.y, -self.z, -self.w)

    def mul(self, other: Quatn) -> Quatn:
        return Quatn(
            self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
            self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
        )

    def rotate_vec(self, v: Vec3n) -> Vec3n:
        var qv = Vec3n(self.x, self.y, self.z)
        var t = qv.cross(v) * 2.0
        return v + t * self.w + qv.cross(t)

    @staticmethod
    def from_axis_angle(axis: Vec3n, rad: Float64) -> Quatn:
        var n = axis.normalized()
        if n.len_sq() < 1e-12:
            return Quatn.identity()
        var half = rad * 0.5
        var s = sin(half)
        return Quatn(n.x * s, n.y * s, n.z * s, cos(half)).normalized()

    @staticmethod
    def from_euler_pyr(pitch_deg: Float64, yaw_deg: Float64, roll_deg: Float64) -> Quatn:
        """Character-POV Euler (Y-up, +Z forward, +X character left):
        pitch + = lean forward (+X axis), yaw + = turn left (+Y axis), roll + = tilt left (-Z axis).
        """
        var q_yaw = Quatn.from_axis_angle(Vec3n(0.0, 1.0, 0.0), yaw_deg * NEKO_DEG2RAD)
        var q_pitch = Quatn.from_axis_angle(Vec3n(1.0, 0.0, 0.0), pitch_deg * NEKO_DEG2RAD)
        var q_roll = Quatn.from_axis_angle(Vec3n(0.0, 0.0, -1.0), roll_deg * NEKO_DEG2RAD)
        return q_yaw.mul(q_pitch).mul(q_roll).normalized()

    @staticmethod
    def from_basis(bx: Vec3n, by: Vec3n, bz: Vec3n) -> Quatn:
        """Constructs a unit quaternion from 3 orthonormal column basis vectors (bx, by, bz)."""
        var m00 = bx.x
        var m10 = bx.y
        var m20 = bx.z
        var m01 = by.x
        var m11 = by.y
        var m21 = by.z
        var m02 = bz.x
        var m12 = bz.y
        var m22 = bz.z
        var tr = m00 + m11 + m22
        if tr > 0.0:
            var s = sqrt(tr + 1.0) * 2.0
            return Quatn((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s).normalized()
        elif m00 > m11 and m00 > m22:
            var s = sqrt(1.0 + m00 - m11 - m22) * 2.0
            return Quatn(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s).normalized()
        elif m11 > m22:
            var s = sqrt(1.0 + m11 - m00 - m22) * 2.0
            return Quatn((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s).normalized()
        else:
            var s = sqrt(1.0 + m22 - m00 - m11) * 2.0
            return Quatn((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s).normalized()

    @staticmethod
    def from_to(a: Vec3n, b: Vec3n) -> Quatn:
        var u = a.normalized()
        var v = b.normalized()
        if u.len_sq() < 1e-12 or v.len_sq() < 1e-12:
            return Quatn.identity()
        var d = _clamp_f64(u.dot(v), -1.0, 1.0)
        if d > 0.99999999:
            return Quatn.identity()
        if d < -0.999999:
            var ortho = Vec3n(1.0, 0.0, 0.0).cross(u)
            if ortho.len_sq() < 1e-8:
                ortho = Vec3n(0.0, 1.0, 0.0).cross(u)
            return Quatn.from_axis_angle(ortho.normalized(), NEKO_PI)
        var c = u.cross(v)
        return Quatn(c.x, c.y, c.z, 1.0 + d).normalized()

    def slerp(self, other: Quatn, t: Float64) -> Quatn:
        """Shortest-path quaternion SLERP supporting both interpolation [0..1] and overshoot (t<0 or t>1)."""
        var a = self.normalized()
        var b = other.normalized()
        var d = a.dot(b)
        if d < 0.0:
            b = b.neg()
            d = -d
        if d > 0.99995:
            return Quatn(
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
                a.w + (b.w - a.w) * t,
            ).normalized()
        var q_rel = a.conj().mul(b).normalized()
        if q_rel.w < 0.0:
            q_rel = q_rel.neg()
        var half_theta = acos(_clamp_f64(q_rel.w, -1.0, 1.0))
        var sin_half = sqrt(max(0.0, 1.0 - q_rel.w * q_rel.w))
        if sin_half < 1e-10:
            return a
        var axis = Vec3n(q_rel.x / sin_half, q_rel.y / sin_half, q_rel.z / sin_half)
        var delta = Quatn.from_axis_angle(axis, 2.0 * half_theta * t)
        return a.mul(delta).normalized()

    def angle_to(self, other: Quatn) -> Float64:
        var d = abs(_clamp_f64(self.normalized().dot(other.normalized()), -1.0, 1.0))
        return 2.0 * acos(d)

    def is_finite(self) -> Bool:
        return isfinite(self.x) and isfinite(self.y) and isfinite(self.z) and isfinite(self.w)


@fieldwise_init
struct RigidTransform(Copyable, ImplicitlyCopyable, Movable):
    """Rigid transform: M(p) = rot.rotate_vec(p) + pos."""

    var rot: Quatn
    var pos: Vec3n

    def __init__(out self):
        self.rot = Quatn.identity()
        self.pos = Vec3n()

    def inverse(self) -> RigidTransform:
        var inv_r = self.rot.conj().normalized()
        var inv_p = inv_r.rotate_vec(self.pos.neg())
        return RigidTransform(inv_r, inv_p)

    def transform_point(self, p: Vec3n) -> Vec3n:
        return self.rot.rotate_vec(p) + self.pos


# =============================================================================
# 2. 6-Ecosystem Bone Auto-Rig Classifier & Bind-Pose Rest Validator
# =============================================================================


def _to_lower_ascii(s: String) -> String:
    var src = s.as_bytes()
    var out = List[UInt8](capacity=len(src))
    for i in range(len(src)):
        var b = src[i]
        if b >= 65 and b <= 90:
            out.append(b + 32)
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def _str_starts_with(s: String, prefix: String) -> Bool:
    var sb = s.as_bytes()
    var pb = prefix.as_bytes()
    if len(pb) > len(sb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _str_ends_with(s: String, suffix: String) -> Bool:
    var sb = s.as_bytes()
    var pb = suffix.as_bytes()
    if len(pb) > len(sb):
        return False
    var off = len(sb) - len(pb)
    for i in range(len(pb)):
        if sb[off + i] != pb[i]:
            return False
    return True


def _str_slice(s: String, start: Int, end: Int) -> String:
    var sb = s.as_bytes()
    var a = max(0, start)
    var b = min(len(sb), end)
    if b <= a:
        return ""
    var out = List[UInt8](capacity=b - a)
    for i in range(a, b):
        out.append(sb[i])
    return String(unsafe_from_utf8=out)


def _str_contains(haystack: String, needle: String) -> Bool:
    var hb = haystack.as_bytes()
    var nb = needle.as_bytes()
    if len(nb) == 0:
        return True
    if len(nb) > len(hb):
        return False
    for i in range(len(hb) - len(nb) + 1):
        var ok = True
        for j in range(len(nb)):
            if hb[i + j] != nb[j]:
                ok = False
                break
        if ok:
            return True
    return False


def _strip_prefix(s: String, prefix: String) -> String:
    if _str_starts_with(s, prefix):
        return _str_slice(s, prefix.byte_length(), s.byte_length())
    return s


def _strip_suffix(s: String, suffix: String) -> String:
    if _str_ends_with(s, suffix):
        return _str_slice(s, 0, s.byte_length() - suffix.byte_length())
    return s


def _alnum_only(s: String) -> String:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        var b = sb[i]
        if (b >= 97 and b <= 122) or (b >= 48 and b <= 57):
            out.append(b)
    return String(unsafe_from_utf8=out)


def detect_human_slot(bone_name: String) -> String:
    """Maps bone names from 6 ecosystems (Mixamo, Blender/Rigify, Unreal, VRoid, 3ds Max Biped, VRM)
    to canonical human slots (`hips`, `spine`, `chest`, `neck`, `head`, `left:upperArm`, etc.).
    """
    var low = _to_lower_ascii(bone_name)
    var side = String("")

    # VRoid J_Bip_L_ / J_Bip_R_ / J_Bip_C_
    if _str_starts_with(low, "j_bip_l_"):
        side = "left"
        low = _strip_prefix(low, "j_bip_l_")
    elif _str_starts_with(low, "j_bip_r_"):
        side = "right"
        low = _strip_prefix(low, "j_bip_r_")
    elif _str_starts_with(low, "j_bip_c_"):
        low = _strip_prefix(low, "j_bip_c_")

    # Strip common ecosystem prefixes
    low = _strip_prefix(low, "mixamorig:")
    low = _strip_prefix(low, "mixamorig")
    low = _strip_prefix(low, "valvebiped.bip01_")
    low = _strip_prefix(low, "bip001 ")
    low = _strip_prefix(low, "bip001_")
    low = _strip_prefix(low, "bip01 ")
    low = _strip_prefix(low, "bip01_")
    low = _strip_prefix(low, "def-")
    low = _strip_prefix(low, "def_")
    low = _strip_prefix(low, "org-")
    low = _strip_prefix(low, "mch-")
    low = _strip_prefix(low, "cc_base_")

    # Detect Biped / delimiter side tokens ("l ", "r ", ".l", ".r", "_l", "_r", "-l", "-r")
    if side.byte_length() == 0:
        if _str_starts_with(low, "l ") or _str_starts_with(low, "l_") or _str_starts_with(low, "l.") or _str_starts_with(low, "l-"):
            side = "left"
            low = _str_slice(low, 2, low.byte_length())
        elif _str_starts_with(low, "r ") or _str_starts_with(low, "r_") or _str_starts_with(low, "r.") or _str_starts_with(low, "r-"):
            side = "right"
            low = _str_slice(low, 2, low.byte_length())
        elif _str_ends_with(low, ".l") or _str_ends_with(low, "_l") or _str_ends_with(low, "-l") or _str_ends_with(low, " l"):
            side = "left"
            low = _str_slice(low, 0, low.byte_length() - 2)
        elif _str_ends_with(low, ".r") or _str_ends_with(low, "_r") or _str_ends_with(low, "-r") or _str_ends_with(low, " r"):
            side = "right"
            low = _str_slice(low, 0, low.byte_length() - 2)
        elif _str_contains(low, "_l_") or _str_contains(low, ".l."):
            side = "left"
        elif _str_contains(low, "_r_") or _str_contains(low, ".r."):
            side = "right"

    var tok = _alnum_only(low)

    # Detect Mixamo / VRM explicit "left" / "right" prefix or suffix
    if side.byte_length() == 0:
        if _str_starts_with(tok, "left"):
            side = "left"
            tok = _strip_prefix(tok, "left")
        elif _str_starts_with(tok, "right"):
            side = "right"
            tok = _strip_prefix(tok, "right")
        elif _str_ends_with(tok, "left"):
            side = "left"
            tok = _strip_suffix(tok, "left")
        elif _str_ends_with(tok, "right"):
            side = "right"
            tok = _strip_suffix(tok, "right")

    # Exclude fingers, toes, eyes, hair, scarf, weapons
    if (
        _str_contains(tok, "thumb")
        or _str_contains(tok, "index")
        or _str_contains(tok, "middle")
        or _str_contains(tok, "ring")
        or _str_contains(tok, "pinky")
        or _str_contains(tok, "little")
        or _str_contains(tok, "toe")
        or _str_contains(tok, "eye")
        or _str_contains(tok, "clavicle")
        or _str_contains(tok, "shoulder")
        or _str_contains(tok, "scarf")
        or _str_contains(tok, "tail")
        or _str_contains(tok, "wing")
    ):
        return ""

    # Center trunk slots
    if tok == "hips" or tok == "hip" or tok == "pelvis" or tok == "rootpelvis":
        return "hips"
    if tok == "chest" or tok == "upperchest" or tok == "spine2" or tok == "spine02" or tok == "spine002" or tok == "spine3" or tok == "spine03" or tok == "spine003" or tok == "ribcage" or tok == "torso":
        return "chest"
    if tok == "spine" or tok == "spine1" or tok == "spine01" or tok == "spine001" or tok == "abdomen" or tok == "waist":
        return "spine"
    if tok == "neck" or tok == "neck1" or tok == "neck01" or tok == "neck001":
        return "neck"
    if tok == "head" or tok == "head1" or tok == "head01" or tok == "head001":
        return "head"

    if side.byte_length() == 0:
        return ""

    # Paired limb slots
    if tok == "upperarm" or tok == "uparm" or tok == "arm" or tok == "humerus":
        return side + ":upperArm"
    if tok == "forearm" or tok == "lowerarm" or tok == "lowarm" or tok == "elbow" or tok == "ulna":
        return side + ":lowerArm"
    if tok == "hand" or tok == "wrist" or tok == "palm":
        return side + ":hand"
    if tok == "upleg" or tok == "upperleg" or tok == "thigh" or tok == "femur":
        return side + ":upperLeg"
    if tok == "leg" or tok == "lowerleg" or tok == "lowleg" or tok == "calf" or tok == "shin" or tok == "tibia":
        return side + ":lowerLeg"
    if tok == "foot" or tok == "ankle":
        return side + ":foot"

    return ""


struct NekoBone(Copyable, Movable):
    var index: Int
    var name: String
    var slot: String
    var parent: Int
    var rest_pos: Vec3n
    var rest_rot: Quatn
    var world_rest_pos: Vec3n

    def __init__(
        out self,
        index: Int,
        name: String,
        parent: Int,
        rest_pos: Vec3n,
        world_rest_pos: Vec3n,
    ):
        self.index = index
        self.name = name
        self.slot = detect_human_slot(name)
        self.parent = parent
        self.rest_pos = rest_pos
        self.rest_rot = Quatn.identity()
        self.world_rest_pos = world_rest_pos


struct NekoLimb(Copyable, Movable):
    var name: String
    var side: String
    var kind: String
    var upper: Int
    var middle: Int
    var end: Int
    var hint_local: Vec3n
    var is_custom_chain: Bool

    def __init__(
        out self,
        name: String,
        side: String,
        kind: String,
        upper: Int,
        middle: Int,
        end: Int,
        hint_local: Vec3n,
        is_custom_chain: Bool = False,
    ):
        self.name = name
        self.side = side
        self.kind = kind
        self.upper = upper
        self.middle = middle
        self.end = end
        self.hint_local = hint_local
        self.is_custom_chain = is_custom_chain


struct NekoRig(Copyable, Movable):
    var name: String
    var bones: List[NekoBone]
    var limbs: List[NekoLimb]
    var height: Float64

    def __init__(out self, name: String = "Ninja", height: Float64 = 1.65):
        self.name = name
        self.bones = List[NekoBone]()
        self.limbs = List[NekoLimb]()
        self.height = height

    def bone_count(self) -> Int:
        return len(self.bones)

    def find_bone_by_slot(self, slot: String) -> Int:
        for i in range(len(self.bones)):
            if self.bones[i].slot == slot:
                return i
        return -1

    def find_bone_by_name(self, name: String) -> Int:
        for i in range(len(self.bones)):
            if self.bones[i].name == name:
                return i
        return -1

    def resolve_bone(self, name_or_slot: String) -> Int:
        var by_slot = self.find_bone_by_slot(name_or_slot)
        if by_slot >= 0:
            return by_slot
        var by_name = self.find_bone_by_name(name_or_slot)
        if by_name >= 0:
            return by_name
        var detected = detect_human_slot(name_or_slot)
        if detected.byte_length() > 0:
            return self.find_bone_by_slot(detected)
        return -1

    def find_limb(self, limb_name: String) -> Int:
        for i in range(len(self.limbs)):
            if self.limbs[i].name == limb_name:
                return i
        return -1

    def mirror_bone_index(self, bone_idx: Int) -> Int:
        if bone_idx < 0 or bone_idx >= len(self.bones):
            return bone_idx
        var slot = self.bones[bone_idx].slot
        if _str_starts_with(slot, "left:"):
            var swapped = "right:" + _strip_prefix(slot, "left:")
            var idx = self.find_bone_by_slot(swapped)
            if idx >= 0:
                return idx
        elif _str_starts_with(slot, "right:"):
            var swapped = "left:" + _strip_prefix(slot, "right:")
            var idx = self.find_bone_by_slot(swapped)
            if idx >= 0:
                return idx
        return bone_idx


def _add_bone_world(mut rig: NekoRig, name: String, parent: Int, world_pos: Vec3n):
    var idx = len(rig.bones)
    var local_pos = world_pos
    if parent >= 0:
        local_pos = world_pos - rig.bones[parent].world_rest_pos
    rig.bones.append(NekoBone(idx, name, parent, local_pos, world_pos))


def make_ninja_rig() -> NekoRig:
    """Builds a 1.65 m standing Mixamo-style humanoid ninja rig (17 core + 2 scarf extra-IK = 19 bones)."""
    var rig = NekoRig("FlintNinja", 1.65)
    # Trunk (0..4)
    _add_bone_world(rig, "mixamorig:Hips", -1, Vec3n(0.0, 0.92, 0.0))
    _add_bone_world(rig, "mixamorig:Spine", 0, Vec3n(0.0, 1.07, 0.0))
    _add_bone_world(rig, "mixamorig:Spine2", 1, Vec3n(0.0, 1.28, 0.0))
    _add_bone_world(rig, "mixamorig:Neck", 2, Vec3n(0.0, 1.44, 0.0))
    _add_bone_world(rig, "mixamorig:Head", 3, Vec3n(0.0, 1.56, 0.0))
    # Left arm (5..7) — A-pose slight outward + slight backward elbow hint
    _add_bone_world(rig, "mixamorig:LeftArm", 2, Vec3n(0.18, 1.38, 0.0))
    _add_bone_world(rig, "mixamorig:LeftForeArm", 5, Vec3n(0.44, 1.33, -0.02))
    _add_bone_world(rig, "mixamorig:LeftHand", 6, Vec3n(0.68, 1.28, 0.0))
    # Right arm (8..10)
    _add_bone_world(rig, "mixamorig:RightArm", 2, Vec3n(-0.18, 1.38, 0.0))
    _add_bone_world(rig, "mixamorig:RightForeArm", 8, Vec3n(-0.44, 1.33, -0.02))
    _add_bone_world(rig, "mixamorig:RightHand", 9, Vec3n(-0.68, 1.28, 0.0))
    # Left leg (11..13) — feet at y = 0.0, knee +0.02 z natural forward hint
    _add_bone_world(rig, "mixamorig:LeftUpLeg", 0, Vec3n(0.10, 0.90, 0.0))
    _add_bone_world(rig, "mixamorig:LeftLeg", 11, Vec3n(0.10, 0.46, 0.02))
    _add_bone_world(rig, "mixamorig:LeftFoot", 12, Vec3n(0.10, 0.0, 0.0))
    # Right leg (14..16)
    _add_bone_world(rig, "mixamorig:RightUpLeg", 0, Vec3n(-0.10, 0.90, 0.0))
    _add_bone_world(rig, "mixamorig:RightLeg", 14, Vec3n(-0.10, 0.46, 0.02))
    _add_bone_world(rig, "mixamorig:RightFoot", 15, Vec3n(-0.10, 0.0, 0.0))
    # Extra-IK chain: trailing ninja scarf (17..18)
    _add_bone_world(rig, "ninja:ScarfMid", 3, Vec3n(0.0, 1.38, -0.18))
    _add_bone_world(rig, "ninja:ScarfTip", 17, Vec3n(0.0, 1.28, -0.38))

    # 4 standard humanoid limbs + 1 custom scarf chain
    rig.limbs.append(NekoLimb("leftFoot", "left", "leg", 11, 12, 13, Vec3n(0.0, 0.0, 1.0), False))
    rig.limbs.append(NekoLimb("rightFoot", "right", "leg", 14, 15, 16, Vec3n(0.0, 0.0, 1.0), False))
    rig.limbs.append(NekoLimb("leftHand", "left", "arm", 5, 6, 7, Vec3n(0.0, 0.0, -1.0), False))
    rig.limbs.append(NekoLimb("rightHand", "right", "arm", 8, 9, 10, Vec3n(0.0, 0.0, -1.0), False))
    rig.limbs.append(NekoLimb("scarf", "center", "chain", 3, 17, 18, Vec3n(0.0, -1.0, -1.0), True))
    return rig^


def get_rest_world_positions(rig: NekoRig) -> List[Vec3n]:
    var out = List[Vec3n](capacity=len(rig.bones))
    for i in range(len(rig.bones)):
        out.append(rig.bones[i].world_rest_pos)
    return out^


def validate_rest_stands(rig: NekoRig, rest_positions: List[Vec3n]) -> Bool:
    """Validates that a candidate rest pose is a clean standing A/T-pose (legs down dot > 0.9,
    arms straight & outward) rather than a corrupted mid-crouch or mid-action pose.
    """
    if len(rest_positions) != len(rig.bones):
        return False
    var hips = rig.find_bone_by_slot("hips")
    var l_hip = rig.find_bone_by_slot("left:upperLeg")
    var l_knee = rig.find_bone_by_slot("left:lowerLeg")
    var l_foot = rig.find_bone_by_slot("left:foot")
    var r_hip = rig.find_bone_by_slot("right:upperLeg")
    var r_knee = rig.find_bone_by_slot("right:lowerLeg")
    var r_foot = rig.find_bone_by_slot("right:foot")
    var l_sh = rig.find_bone_by_slot("left:upperArm")
    var l_el = rig.find_bone_by_slot("left:lowerArm")
    var l_ha = rig.find_bone_by_slot("left:hand")
    var r_sh = rig.find_bone_by_slot("right:upperArm")
    var r_el = rig.find_bone_by_slot("right:lowerArm")
    var r_ha = rig.find_bone_by_slot("right:hand")
    if (
        hips < 0
        or l_hip < 0
        or l_knee < 0
        or l_foot < 0
        or r_hip < 0
        or r_knee < 0
        or r_foot < 0
        or l_sh < 0
        or l_el < 0
        or l_ha < 0
        or r_sh < 0
        or r_el < 0
        or r_ha < 0
    ):
        return False

    var down = Vec3n(0.0, -1.0, 0.0)
    var lu = (rest_positions[l_knee] - rest_positions[l_hip]).normalized()
    var ll = (rest_positions[l_foot] - rest_positions[l_knee]).normalized()
    var ru = (rest_positions[r_knee] - rest_positions[r_hip]).normalized()
    var rl = (rest_positions[r_foot] - rest_positions[r_knee]).normalized()
    if lu.dot(down) <= 0.9 or ll.dot(down) <= 0.9 or ru.dot(down) <= 0.9 or rl.dot(down) <= 0.9:
        return False

    # Check hips are well above feet
    var foot_y = 0.5 * (rest_positions[l_foot].y + rest_positions[r_foot].y)
    if rest_positions[hips].y - foot_y < rig.height * 0.35:
        return False

    # Arms straight & outward (A-pose or T-pose)
    var lua = (rest_positions[l_el] - rest_positions[l_sh]).normalized()
    var lla = (rest_positions[l_ha] - rest_positions[l_el]).normalized()
    var rua = (rest_positions[r_el] - rest_positions[r_sh]).normalized()
    var rla = (rest_positions[r_ha] - rest_positions[r_el]).normalized()
    if lua.dot(lla) < 0.75 or rua.dot(rla) < 0.75:
        return False
    if lua.x < 0.35 or rua.x > -0.35:
        return False
    return True


def compute_inverse_bind_transforms(rig: NekoRig) -> List[RigidTransform]:
    """Computes world-space inverse-bind rigid transforms from the rig's standing bind pose."""
    var invs = List[RigidTransform](capacity=len(rig.bones))
    for i in range(len(rig.bones)):
        var bind_tf = RigidTransform(Quatn.identity(), rig.bones[i].world_rest_pos)
        invs.append(bind_tf.inverse())
    return invs^


def extract_bind_rest_from_inverses(rig: NekoRig, inv_binds: List[RigidTransform]) -> List[Vec3n]:
    """Recovers standing world bind-pose joint positions by inverting inverse-bind transforms."""
    var n = min(len(rig.bones), len(inv_binds))
    var out = List[Vec3n](capacity=n)
    for i in range(n):
        var world_tf = inv_binds[i].inverse()
        out.append(world_tf.pos)
    return out^


# =============================================================================
# 3. Forward Kinematics & Analytic 2-Bone IK with Anti-Flip Pole Hints
# =============================================================================


def make_rest_local_pose(rig: NekoRig) -> Tuple[List[Quatn], List[Vec3n]]:
    var n = len(rig.bones)
    var q = List[Quatn](capacity=n)
    var p = List[Vec3n](capacity=n)
    for i in range(n):
        q.append(rig.bones[i].rest_rot)
        p.append(rig.bones[i].rest_pos)
    return (q^, p^)


def compute_fk(rig: NekoRig, local_q: List[Quatn], local_p: List[Vec3n]) -> Tuple[List[Quatn], List[Vec3n]]:
    var n = len(rig.bones)
    var wq = List[Quatn](capacity=n)
    var wp = List[Vec3n](capacity=n)
    for i in range(n):
        var par = rig.bones[i].parent
        if par < 0:
            wq.append(local_q[i].normalized())
            wp.append(local_p[i])
        else:
            var pq = wq[par]
            var pp = wp[par]
            wq.append(pq.mul(local_q[i]).normalized())
            wp.append(pp + pq.rotate_vec(local_p[i]))
    return (wq^, wp^)


def solve_two_bone_ik(
    a: Vec3n,
    b: Vec3n,
    c: Vec3n,
    target: Vec3n,
    hint: Vec3n,
) -> Tuple[Quatn, Quatn, Bool]:
    """Analytic 2-bone IK solver with safe reach clamping and anti-flip pole-hint blending.
    Returns `(upper_world_delta, middle_world_delta, reached)`.
    """
    var ab = b - a
    var bc = c - b
    var l1 = ab.length()
    var l2 = bc.length()
    if l1 < 1e-7 or l2 < 1e-7:
        return (Quatn.identity(), Quatn.identity(), False)

    var size = l1 + l2
    var min_d = abs(l1 - l2) + size * 1e-4
    var max_d = size * 0.99995

    var d_vec = target - a
    var raw_dist = d_vec.length()
    var reached = (raw_dist >= min_d) and (raw_dist <= max_d)
    var dist = _clamp_f64(raw_dist, min_d, max_d)

    var dir = d_vec.normalized()
    if dir.len_sq() < 1e-12:
        dir = (c - a).normalized()
        if dir.len_sq() < 1e-12:
            dir = Vec3n(0.0, -1.0, 0.0)

    # Law of cosines at upper joint a
    var cos_alpha = _clamp_f64((l1 * l1 + dist * dist - l2 * l2) / (2.0 * l1 * dist), -1.0, 1.0)
    var sin_alpha = sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))

    # Construct hint direction orthogonal to dir
    var hint_perp = hint - dir * hint.dot(dir)
    if hint_perp.len_sq() < 1e-10:
        var fallback_axis = Vec3n(0.0, 0.0, 1.0)
        if abs(dir.dot(fallback_axis)) > 0.9:
            fallback_axis = Vec3n(1.0, 0.0, 0.0)
        hint_perp = fallback_axis - dir * fallback_axis.dot(dir)
    var hint_dir = hint_perp.normalized()

    # Preserve existing bend plane when bent, smoothly blend to hint when nearly straight (anti-flip!)
    var ac_dir = (c - a).normalized()
    var cur_bend_vec = ab - ac_dir * ab.dot(ac_dir)
    var cur_bend_ratio = cur_bend_vec.length() / l1
    var cur_proj = cur_bend_vec - dir * cur_bend_vec.dot(dir)

    var pole_dir = hint_dir
    if cur_proj.len_sq() > 1e-10:
        var cur_u = cur_proj.normalized()
        var align = cur_u.dot(hint_dir)
        # If the limb is bent on the valid side (not hyperextended opposite to hint), preserve plane
        if align > -0.25:
            var w_cur = _clamp_f64((cur_bend_ratio - 0.06) / 0.24, 0.0, 1.0)
            var blended = cur_u * w_cur + hint_dir * (1.0 - w_cur)
            if blended.len_sq() > 1e-10:
                pole_dir = blended.normalized()

    var b_target = a + dir * (l1 * cos_alpha) + pole_dir * (l1 * sin_alpha)
    var c_target = a + dir * dist

    var u0 = ab.normalized()
    var u1 = (b_target - a).normalized()
    var upper_delta = Quatn.from_to(u0, u1)

    var l0 = bc.normalized()
    var l0_rot = upper_delta.rotate_vec(l0)
    var l1_dir = (c_target - b_target).normalized()
    var mid_extra = Quatn.from_to(l0_rot, l1_dir)
    var middle_world_delta = mid_extra.mul(upper_delta).normalized()

    return (upper_delta, middle_world_delta, reached)


def apply_limb_ik(
    rig: NekoRig,
    mut pose_q: List[Quatn],
    mut pose_p: List[Vec3n],
    limb_idx: Int,
    target: Vec3n,
    lock_rot: Bool,
    target_rot: Quatn,
    blend_weight: Float64,
) -> Bool:
    """Applies world-space 2-bone IK to `limb_idx` with optional end-effector world rotation lock."""
    if limb_idx < 0 or limb_idx >= len(rig.limbs):
        return False
    var w = _clamp_f64(blend_weight, 0.0, 1.0)
    if w <= 1e-9:
        return True

    var u = rig.limbs[limb_idx].upper
    var m = rig.limbs[limb_idx].middle
    var e = rig.limbs[limb_idx].end

    var fk0 = compute_fk(rig, pose_q, pose_p)
    var wq = fk0[0].copy()
    var wp = fk0[1].copy()

    # Rotate pole hint into character's current facing frame
    var world_hint = wq[0].rotate_vec(rig.limbs[limb_idx].hint_local)
    var solved = solve_two_bone_ik(wp[u], wp[m], wp[e], target, world_hint)
    var upper_d = Quatn.identity().slerp(solved[0], w)
    var mid_d = Quatn.identity().slerp(solved[1], w)

    # Convert solved world rotations back into local joint rotations
    var u_par = rig.bones[u].parent
    var wq_u_par = Quatn.identity() if u_par < 0 else wq[u_par]
    var wq_u_new = upper_d.mul(wq[u]).normalized()
    pose_q[u] = wq_u_par.conj().mul(wq_u_new).normalized()

    var wq_m_new = mid_d.mul(wq[m]).normalized()
    pose_q[m] = wq_u_new.conj().mul(wq_m_new).normalized()

    if lock_rot:
        var desired_e_world = wq[e].slerp(target_rot.normalized(), w)
        pose_q[e] = wq_m_new.conj().mul(desired_e_world).normalized()

    return solved[2]


# =============================================================================
# 4. Timeline Keyframes, Easing, Pins, Prop Holds & Animator Tools
# =============================================================================


def eval_ease(t_raw: Float64, ease: String) -> Float64:
    var t = _clamp_f64(t_raw, 0.0, 1.0)
    if ease == "hold":
        return 1.0 if t >= 1.0 else 0.0
    if ease == "linear":
        return t
    if ease == "in":
        return t * t * t
    if ease == "out":
        var u = 1.0 - t
        return 1.0 - u * u * u
    # "auto" or "smooth": C1 Hermite smoothstep
    return t * t * (3.0 - 2.0 * t)


struct AnimKey(Copyable, Movable):
    var frame: Int
    var q: Quatn
    var p: Vec3n
    var has_p: Bool
    var ease: String

    def __init__(
        out self,
        frame: Int,
        q: Quatn,
        p: Vec3n = Vec3n(),
        has_p: Bool = False,
        ease: String = "auto",
    ):
        self.frame = frame
        self.q = q.normalized()
        self.p = p
        self.has_p = has_p
        self.ease = ease


struct LimbPin(Copyable, Movable):
    var id: String
    var limb: String
    var start: Int
    var end: Int
    var pos: Vec3n
    var rot: Quatn
    var lock_rot: Bool
    var ease_frames: Int

    def __init__(
        out self,
        id: String,
        limb: String,
        start: Int,
        end: Int,
        pos: Vec3n,
        rot: Quatn = Quatn.identity(),
        lock_rot: Bool = True,
        ease_frames: Int = 0,
    ):
        self.id = id
        self.limb = limb
        self.start = start
        self.end = end
        self.pos = pos
        self.rot = rot.normalized()
        self.lock_rot = lock_rot
        self.ease_frames = ease_frames


struct PropHold(Copyable, Movable):
    var prop: String
    var frame: Int
    var bone: String
    var offset: Vec3n
    var euler_deg: Vec3n

    def __init__(
        out self,
        prop: String,
        frame: Int,
        bone: String,
        offset: Vec3n = Vec3n(),
        euler_deg: Vec3n = Vec3n(),
    ):
        self.prop = prop
        self.frame = frame
        self.bone = bone
        self.offset = offset
        self.euler_deg = euler_deg


struct BoneTrack(Copyable, Movable):
    var keys: List[AnimKey]

    def __init__(out self):
        self.keys = List[AnimKey]()


struct NekoClip(Copyable, Movable):
    var name: String
    var fps: Int
    var length: Int
    var loop: Bool
    var tracks: List[BoneTrack]
    var pins: List[LimbPin]
    var holds: List[PropHold]

    def __init__(out self, name: String, bone_count: Int, fps: Int = 30, length: Int = 30, loop: Bool = True):
        self.name = name
        self.fps = fps
        self.length = length
        self.loop = loop
        self.tracks = List[BoneTrack](capacity=bone_count)
        for _ in range(bone_count):
            self.tracks.append(BoneTrack())
        self.pins = List[LimbPin]()
        self.holds = List[PropHold]()

    def set_key(
        mut self,
        bone_idx: Int,
        frame: Int,
        q: Quatn,
        p: Vec3n = Vec3n(),
        has_p: Bool = False,
        ease: String = "auto",
    ):
        if bone_idx < 0 or bone_idx >= len(self.tracks):
            return
        var k = AnimKey(frame, q, p, has_p, ease)
        var n = len(self.tracks[bone_idx].keys)
        for i in range(n):
            if self.tracks[bone_idx].keys[i].frame == frame:
                self.tracks[bone_idx].keys[i] = k^
                return
            if self.tracks[bone_idx].keys[i].frame > frame:
                # Insert sorted by frame
                var new_keys = List[AnimKey](capacity=n + 1)
                for j in range(i):
                    new_keys.append(self.tracks[bone_idx].keys[j].copy())
                new_keys.append(k^)
                for j in range(i, n):
                    new_keys.append(self.tracks[bone_idx].keys[j].copy())
                self.tracks[bone_idx].keys = new_keys^
                return
        self.tracks[bone_idx].keys.append(k^)

    def set_rot_key(mut self, bone_idx: Int, frame: Int, q: Quatn, ease: String = "auto"):
        self.set_key(bone_idx, frame, q, Vec3n(), False, ease)

    def add_pin(mut self, var pin: LimbPin):
        for i in range(len(self.pins)):
            if self.pins[i].id == pin.id:
                self.pins[i] = pin^
                return
        self.pins.append(pin^)

    def remove_pin(mut self, id_or_limb: String) -> Int:
        var kept = List[LimbPin]()
        var removed = 0
        for i in range(len(self.pins)):
            if self.pins[i].id == id_or_limb or self.pins[i].limb == id_or_limb:
                removed += 1
            else:
                kept.append(self.pins[i].copy())
        self.pins = kept^
        return removed

    def add_hold(mut self, var hold: PropHold):
        self.holds.append(hold^)


struct PropWorldState(Copyable, Movable):
    var prop: String
    var bone: String
    var visible: Bool
    var pos: Vec3n
    var rot: Quatn

    def __init__(out self, prop: String, bone: String, visible: Bool, pos: Vec3n, rot: Quatn):
        self.prop = prop
        self.bone = bone
        self.visible = visible
        self.pos = pos
        self.rot = rot


struct EvaluatedPose(Copyable, Movable):
    var local_q: List[Quatn]
    var local_p: List[Vec3n]
    var world_q: List[Quatn]
    var world_p: List[Vec3n]
    var props: List[PropWorldState]

    def __init__(
        out self,
        var local_q: List[Quatn],
        var local_p: List[Vec3n],
        var world_q: List[Quatn],
        var world_p: List[Vec3n],
        var props: List[PropWorldState],
    ):
        self.local_q = local_q^
        self.local_p = local_p^
        self.world_q = world_q^
        self.world_p = world_p^
        self.props = props^


def _sample_track(
    track: BoneTrack,
    rest_q: Quatn,
    rest_p: Vec3n,
    frame_f: Float64,
) -> Tuple[Quatn, Vec3n, Bool]:
    var n = len(track.keys)
    if n == 0:
        return (rest_q, rest_p, False)
    if frame_f <= Float64(track.keys[0].frame):
        var k0 = track.keys[0].copy()
        return (k0.q, k0.p if k0.has_p else rest_p, k0.has_p)
    if frame_f >= Float64(track.keys[n - 1].frame):
        var kn = track.keys[n - 1].copy()
        return (kn.q, kn.p if kn.has_p else rest_p, kn.has_p)

    var lo = 0
    for i in range(n - 1):
        if Float64(track.keys[i + 1].frame) >= frame_f:
            lo = i
            break
    var a = track.keys[lo].copy()
    var b = track.keys[lo + 1].copy()
    var span = Float64(b.frame - a.frame)
    var raw_t = 0.0 if span <= 1e-9 else (frame_f - Float64(a.frame)) / span
    var t = eval_ease(raw_t, a.ease)
    var q = a.q.slerp(b.q, t)
    var p = rest_p
    var has_p = False
    if a.has_p and b.has_p:
        p = a.p.lerp(b.p, t)
        has_p = True
    elif a.has_p:
        p = a.p
        has_p = True
    elif b.has_p:
        p = b.p
        has_p = True
    return (q, p, has_p)


def pin_weight_at(pin: LimbPin, frame_f: Float64, clip_length: Int) -> Float64:
    var start_f = Float64(pin.start)
    if frame_f < start_f:
        return 0.0
    var has_end = pin.end >= 0
    var end_f = Float64(pin.end) if has_end else Float64(clip_length + 1)
    if has_end and frame_f >= end_f:
        return 0.0
    if pin.ease_frames <= 0:
        return 1.0
    var ef = Float64(pin.ease_frames)
    var w_in = eval_ease((frame_f - start_f) / ef, "smooth")
    var w_out = 1.0
    if has_end:
        w_out = eval_ease((end_f - frame_f) / ef, "smooth")
    return min(w_in, w_out)


def evaluate_clip_pose(rig: NekoRig, clip: NekoClip, frame_f: Float64) -> EvaluatedPose:
    """Samples tracks with easing & SLERP, resolves active LimbPins with ease-in/out IK,
    recomputes FK, and computes active PropHold world transforms.
    """
    var n = len(rig.bones)
    var local_q = List[Quatn](capacity=n)
    var local_p = List[Vec3n](capacity=n)

    for b in range(n):
        if b < len(clip.tracks):
            var samp = _sample_track(clip.tracks[b], rig.bones[b].rest_rot, rig.bones[b].rest_pos, frame_f)
            local_q.append(samp[0])
            local_p.append(samp[1])
        else:
            local_q.append(rig.bones[b].rest_rot)
            local_p.append(rig.bones[b].rest_pos)

    # Resolve active limb pins
    for p_idx in range(len(clip.pins)):
        var w = pin_weight_at(clip.pins[p_idx], frame_f, clip.length)
        if w > 1e-6:
            var limb_idx = rig.find_limb(clip.pins[p_idx].limb)
            if limb_idx >= 0:
                _ = apply_limb_ik(
                    rig,
                    local_q,
                    local_p,
                    limb_idx,
                    clip.pins[p_idx].pos,
                    clip.pins[p_idx].lock_rot,
                    clip.pins[p_idx].rot,
                    w,
                )

    var fk = compute_fk(rig, local_q, local_p)
    var world_q = fk[0].copy()
    var world_p = fk[1].copy()

    # Resolve active PropHolds (latest hold with hold.frame <= frame_f per unique prop name)
    var prop_names = List[String]()
    for h in range(len(clip.holds)):
        var seen = False
        for k in range(len(prop_names)):
            if prop_names[k] == clip.holds[h].prop:
                seen = True
                break
        if not seen:
            prop_names.append(clip.holds[h].prop)

    var prop_states = List[PropWorldState](capacity=len(prop_names))
    for k in range(len(prop_names)):
        var pname = prop_names[k]
        var best_idx = -1
        var best_frame = -1000000
        for h in range(len(clip.holds)):
            if clip.holds[h].prop == pname and Float64(clip.holds[h].frame) <= frame_f + 1e-6:
                if clip.holds[h].frame >= best_frame:
                    best_frame = clip.holds[h].frame
                    best_idx = h
        if best_idx < 0 or clip.holds[best_idx].bone.byte_length() == 0:
            prop_states.append(PropWorldState(pname, "", False, Vec3n(), Quatn.identity()))
        else:
            var h_item = clip.holds[best_idx].copy()
            var b_idx = rig.resolve_bone(h_item.bone)
            if b_idx < 0:
                prop_states.append(PropWorldState(pname, h_item.bone, False, Vec3n(), Quatn.identity()))
            else:
                var local_prop_rot = Quatn.from_euler_pyr(
                    h_item.euler_deg.x, h_item.euler_deg.y, h_item.euler_deg.z
                )
                var wp = world_p[b_idx] + world_q[b_idx].rotate_vec(h_item.offset)
                var wq = world_q[b_idx].mul(local_prop_rot).normalized()
                prop_states.append(PropWorldState(pname, h_item.bone, True, wp, wq))

    return EvaluatedPose(local_q^, local_p^, world_q^, world_p^, prop_states^)


def tween_pose(mut clip: NekoClip, frame: Int, ratio: Float64):
    """Inserts a breakdown (0..1) or overshoot (<0 or >1) keyframe between previous and next keys."""
    for b in range(len(clip.tracks)):
        var n = len(clip.tracks[b].keys)
        var prev_idx = -1
        var next_idx = -1
        for i in range(n):
            var kf = clip.tracks[b].keys[i].frame
            if kf < frame:
                prev_idx = i
            elif kf > frame and next_idx < 0:
                next_idx = i
                break
        if prev_idx >= 0 and next_idx >= 0:
            var kp = clip.tracks[b].keys[prev_idx].copy()
            var kn = clip.tracks[b].keys[next_idx].copy()
            var q_new = kp.q.slerp(kn.q, ratio)
            var p_new = Vec3n()
            var has_p = False
            if kp.has_p and kn.has_p:
                p_new = kp.p.lerp(kn.p, ratio)
                has_p = True
            clip.set_key(b, frame, q_new, p_new, has_p, "auto")


def apply_over_range_edit(
    mut clip: NekoClip,
    bone_idx: Int,
    delta_q: Quatn,
    start_f: Int,
    end_f: Int,
    fade: Int,
    hold_mode: Bool,
):
    """Applies neko-animator's `over/fade/hold` additive or override correction across `[start_f, end_f]`."""
    if bone_idx < 0 or bone_idx >= len(clip.tracks) or end_f < start_f:
        return
    var count = end_f - start_f + 1
    var orig_q = List[Quatn](capacity=count)
    var orig_p = List[Vec3n](capacity=count)
    var orig_has_p = List[Bool](capacity=count)

    # Snapshot original sampled track values before mutation
    for offset in range(count):
        var f = start_f + offset
        var samp = _sample_track(clip.tracks[bone_idx], Quatn.identity(), Vec3n(), Float64(f))
        orig_q.append(samp[0])
        orig_p.append(samp[1])
        orig_has_p.append(samp[2])

    var target_q = delta_q.normalized()
    for offset in range(count):
        var f = start_f + offset
        var w = 1.0
        if fade > 0:
            var w_in = eval_ease(Float64(f - start_f) / Float64(fade), "smooth")
            var w_out = eval_ease(Float64(end_f - f) / Float64(fade), "smooth")
            w = min(w_in, w_out)
        var q_out: Quatn
        if hold_mode:
            q_out = orig_q[offset].slerp(target_q, w)
        else:
            var step_q = Quatn.identity().slerp(target_q, w)
            q_out = step_q.mul(orig_q[offset]).normalized()
        clip.set_key(bone_idx, f, q_out, orig_p[offset], orig_has_p[offset], "linear")


def mirror_quat_x(q: Quatn) -> Quatn:
    """Mirrors a unit quaternion across the YZ sagittal plane (X -> -X, flipping yaw & roll, keeping pitch)."""
    return Quatn(q.x, -q.y, -q.z, q.w).normalized()


def _mirror_limb_name(limb: String) -> String:
    if limb == "leftFoot":
        return "rightFoot"
    if limb == "rightFoot":
        return "leftFoot"
    if limb == "leftHand":
        return "rightHand"
    if limb == "rightHand":
        return "leftHand"
    return limb


def _mirror_bone_ref(bone: String) -> String:
    if bone == "leftHand":
        return "rightHand"
    if bone == "rightHand":
        return "leftHand"
    if bone == "left:hand":
        return "right:hand"
    if bone == "right:hand":
        return "left:hand"
    return bone


def mirror_clip_lr(rig: NekoRig, clip: NekoClip) -> NekoClip:
    """Swaps left/right bone tracks, pins, and prop holds while mirroring X/yaw/roll symmetry."""
    var n = len(rig.bones)
    var out = NekoClip(clip.name + "_Mirrored", n, clip.fps, clip.length, clip.loop)
    for b in range(n):
        var src_b = rig.mirror_bone_index(b)
        if src_b >= 0 and src_b < len(clip.tracks):
            for k in range(len(clip.tracks[src_b].keys)):
                var key = clip.tracks[src_b].keys[k].copy()
                var mq = mirror_quat_x(key.q)
                var mp = Vec3n(-key.p.x, key.p.y, key.p.z)
                out.set_key(b, key.frame, mq, mp, key.has_p, key.ease)

    for i in range(len(clip.pins)):
        var pin = clip.pins[i].copy()
        var mp = Vec3n(-pin.pos.x, pin.pos.y, pin.pos.z)
        var mq = mirror_quat_x(pin.rot)
        out.add_pin(
            LimbPin(
                pin.id + "_m",
                _mirror_limb_name(pin.limb),
                pin.start,
                pin.end,
                mp,
                mq,
                pin.lock_rot,
                pin.ease_frames,
            )
        )

    for i in range(len(clip.holds)):
        var h = clip.holds[i].copy()
        out.add_hold(
            PropHold(
                h.prop,
                h.frame,
                _mirror_bone_ref(h.bone),
                Vec3n(-h.offset.x, h.offset.y, h.offset.z),
                Vec3n(h.euler_deg.x, -h.euler_deg.y, -h.euler_deg.z),
            )
        )
    return out^


# =============================================================================
# 5. 18-Point OpenPose 2D Photo-to-Pose Fitter
# =============================================================================


@fieldwise_init
struct OpenPose2DPoint(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var conf: Float64

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.conf = 0.0


struct OpenPoseFitResult(Copyable, Movable):
    var local_q: List[Quatn]
    var local_p: List[Vec3n]
    var reproj_error: Float64
    var matched_joints: Int

    def __init__(
        out self,
        var local_q: List[Quatn],
        var local_p: List[Vec3n],
        reproj_error: Float64,
        matched_joints: Int,
    ):
        self.local_q = local_q^
        self.local_p = local_p^
        self.reproj_error = reproj_error
        self.matched_joints = matched_joints


def _openpose_camera_basis(view_deg: Float64) -> Tuple[Vec3n, Vec3n, Vec3n]:
    var rad = view_deg * NEKO_DEG2RAD
    var cam_right = Vec3n(cos(rad), 0.0, -sin(rad))
    var cam_up = Vec3n(0.0, 1.0, 0.0)
    var cam_fwd = Vec3n(-sin(rad), 0.0, -cos(rad))
    return (cam_right, cam_up, cam_fwd)


def _project_point_2d(p: Vec3n, view_deg: Float64, rig_height: Float64) -> OpenPose2DPoint:
    var basis = _openpose_camera_basis(view_deg)
    var span = rig_height * 1.2
    var u = 0.5 + p.dot(basis[0]) / span
    var v = 0.92 - p.dot(basis[1]) / span
    return OpenPose2DPoint(u, v, 1.0)


def _openpose_bone_map(rig: NekoRig) -> List[Int]:
    """Maps OpenPose BODY_18 indices 0..13 to rig bone indices."""
    var m = List[Int](capacity=14)
    m.append(rig.find_bone_by_slot("head"))           # 0: Nose/Head
    m.append(rig.find_bone_by_slot("neck"))           # 1: Neck
    m.append(rig.find_bone_by_slot("right:upperArm")) # 2: RShoulder
    m.append(rig.find_bone_by_slot("right:lowerArm")) # 3: RElbow
    m.append(rig.find_bone_by_slot("right:hand"))     # 4: RWrist
    m.append(rig.find_bone_by_slot("left:upperArm"))  # 5: LShoulder
    m.append(rig.find_bone_by_slot("left:lowerArm"))  # 6: LElbow
    m.append(rig.find_bone_by_slot("left:hand"))      # 7: LWrist
    m.append(rig.find_bone_by_slot("right:upperLeg")) # 8: RHip
    m.append(rig.find_bone_by_slot("right:lowerLeg")) # 9: RKnee
    m.append(rig.find_bone_by_slot("right:foot"))     # 10: RAnkle
    m.append(rig.find_bone_by_slot("left:upperLeg"))  # 11: LHip
    m.append(rig.find_bone_by_slot("left:lowerLeg"))  # 12: LKnee
    m.append(rig.find_bone_by_slot("left:foot"))      # 13: LAnkle
    return m^


def project_rig_to_openpose_18(rig: NekoRig, world_p: List[Vec3n], view_deg: Float64) -> List[OpenPose2DPoint]:
    """Projects a 3D rig pose into 18 normalized OpenPose BODY_18 2D keypoints at `view_deg`."""
    var bmap = _openpose_bone_map(rig)
    var pts = List[OpenPose2DPoint](capacity=18)
    for i in range(14):
        var b = bmap[i]
        if b >= 0 and b < len(world_p):
            pts.append(_project_point_2d(world_p[b], view_deg, rig.height))
        else:
            pts.append(OpenPose2DPoint(0.5, 0.5, 0.0))
    # 14..17: REye, LEye, REar, LEar offsets relative to head
    var head_p = world_p[bmap[0]] if bmap[0] >= 0 else Vec3n(0.0, 1.56, 0.0)
    pts.append(_project_point_2d(head_p + Vec3n(-0.03, 0.03, 0.06), view_deg, rig.height))
    pts.append(_project_point_2d(head_p + Vec3n(0.03, 0.03, 0.06), view_deg, rig.height))
    pts.append(_project_point_2d(head_p + Vec3n(-0.07, 0.02, 0.0), view_deg, rig.height))
    pts.append(_project_point_2d(head_p + Vec3n(0.07, 0.02, 0.0), view_deg, rig.height))
    return pts^


def _orient_bone_to_2d_segment(
    rig: NekoRig,
    mut local_q: List[Quatn],
    local_p: List[Vec3n],
    bone_idx: Int,
    child_idx: Int,
    kp_a: OpenPose2DPoint,
    kp_b: OpenPose2DPoint,
    view_deg: Float64,
    depth_sign: Float64,
):
    if bone_idx < 0 or child_idx < 0 or kp_a.conf < 0.2 or kp_b.conf < 0.2:
        return
    var fk = compute_fk(rig, local_q, local_p)
    var wq = fk[0].copy()
    var wp = fk[1].copy()
    var cur_vec = wp[child_idx] - wp[bone_idx]
    var seg_len = cur_vec.length()
    if seg_len < 1e-6:
        return

    var basis = _openpose_camera_basis(view_deg)
    var span = rig.height * 1.2
    var du = (kp_b.x - kp_a.x) * span
    var dv = -(kp_b.y - kp_a.y) * span
    var in_plane = basis[0] * du + basis[1] * dv
    var r2 = in_plane.len_sq()
    var z_mag = sqrt(max(0.0, seg_len * seg_len - r2))
    var sgn = 1.0 if depth_sign >= 0.0 else -1.0
    var target_vec = in_plane + basis[2] * (sgn * z_mag)
    var target_dir = target_vec.normalized()
    if target_dir.len_sq() < 1e-12:
        return

    var cur_dir = cur_vec.normalized()
    var delta = Quatn.from_to(cur_dir, target_dir)
    var par = rig.bones[bone_idx].parent
    var wq_par = Quatn.identity() if par < 0 else wq[par]
    var wq_new = delta.mul(wq[bone_idx]).normalized()
    local_q[bone_idx] = wq_par.conj().mul(wq_new).normalized()


def _twist_bone_to_2d_pair(
    rig: NekoRig,
    mut local_q: List[Quatn],
    local_p: List[Vec3n],
    bone_idx: Int,
    axis_child_idx: Int,
    left_idx: Int,
    right_idx: Int,
    kp_left: OpenPose2DPoint,
    kp_right: OpenPose2DPoint,
    view_deg: Float64,
):
    """Twists `bone_idx` around its vertical axis `(axis_child - bone)` so the 3D span
    `(left - right)` projects onto the observed 2D pair `(kp_left - kp_right)`.
    """
    if (
        bone_idx < 0
        or axis_child_idx < 0
        or left_idx < 0
        or right_idx < 0
        or kp_left.conf < 0.2
        or kp_right.conf < 0.2
    ):
        return
    var fk = compute_fk(rig, local_q, local_p)
    var wq = fk[0].copy()
    var wp = fk[1].copy()
    var cur_span = wp[left_idx] - wp[right_idx]
    var span_len = cur_span.length()
    var up_axis = (wp[axis_child_idx] - wp[bone_idx]).normalized()
    if span_len < 1e-6 or up_axis.len_sq() < 1e-12:
        return

    var basis = _openpose_camera_basis(view_deg)
    var img_span = rig.height * 1.2
    var du = (kp_left.x - kp_right.x) * img_span
    var dv = -(kp_left.y - kp_right.y) * img_span
    var in_plane = basis[0] * du + basis[1] * dv
    var z_mag = sqrt(max(0.0, span_len * span_len - in_plane.len_sq()))
    var target_span = (in_plane + basis[2] * z_mag).normalized()

    var cur_perp = (cur_span.normalized() - up_axis * cur_span.normalized().dot(up_axis)).normalized()
    var tgt_perp = (target_span - up_axis * target_span.dot(up_axis)).normalized()
    if cur_perp.len_sq() < 1e-10 or tgt_perp.len_sq() < 1e-10:
        return

    var twist_q = Quatn.from_to(cur_perp, tgt_perp)
    var par = rig.bones[bone_idx].parent
    var wq_par = Quatn.identity() if par < 0 else wq[par]
    var wq_new = twist_q.mul(wq[bone_idx]).normalized()
    local_q[bone_idx] = wq_par.conj().mul(wq_new).normalized()


def fit_openpose_18_to_rig(
    rig: NekoRig,
    keypoints: List[OpenPose2DPoint],
    view_deg: Float64 = 0.0,
) -> OpenPoseFitResult:
    """Fits 18 normalized OpenPose 2D keypoints at camera angle `view_deg` onto `rig`,
    solving hip height, pelvis/chest yaw, and upper/lower limb orientations and returning mean 2D reprojection error.
    """
    var rest = make_rest_local_pose(rig)
    var local_q = rest[0].copy()
    var local_p = rest[1].copy()
    if len(keypoints) < 14:
        return OpenPoseFitResult(local_q^, local_p^, 1.0, 0)

    var span = rig.height * 1.2
    var basis = _openpose_camera_basis(view_deg)
    var bmap = _openpose_bone_map(rig)
    var hips_idx = rig.find_bone_by_slot("hips")
    var spine_idx = rig.find_bone_by_slot("spine")
    var chest_idx = rig.find_bone_by_slot("chest")

    # 1. Twist hips so (LHip - RHip) matches observed 2D hip width & align hip midpoint in 2D
    if keypoints[8].conf > 0.2 and keypoints[11].conf > 0.2:
        _twist_bone_to_2d_pair(
            rig, local_q, local_p, hips_idx, spine_idx, bmap[11], bmap[8], keypoints[11], keypoints[8], view_deg
        )
        var fk_h = compute_fk(rig, local_q, local_p)
        var wp_h = fk_h[1].copy()
        var cur_mid_3d = (wp_h[bmap[8]] + wp_h[bmap[11]]) * 0.5
        var cur_mid_2d = _project_point_2d(cur_mid_3d, view_deg, rig.height)
        var target_u = 0.5 * (keypoints[8].x + keypoints[11].x)
        var target_v = 0.5 * (keypoints[8].y + keypoints[11].y)
        var du = (target_u - cur_mid_2d.x) * span
        var dv = -(target_v - cur_mid_2d.y) * span
        local_p[0] = local_p[0] + basis[0] * du + basis[1] * dv

    # 2. Orient spine toward Neck(1) and twist chest so (LShoulder - RShoulder) matches 2D shoulders
    if keypoints[8].conf > 0.2 and keypoints[11].conf > 0.2 and keypoints[1].conf > 0.2:
        var fk_s = compute_fk(rig, local_q, local_p)
        var spine_2d = _project_point_2d(fk_s[1][spine_idx], view_deg, rig.height)
        _orient_bone_to_2d_segment(rig, local_q, local_p, spine_idx, bmap[1], spine_2d, keypoints[1], view_deg, -1.0)
        _twist_bone_to_2d_pair(
            rig, local_q, local_p, chest_idx, bmap[1], bmap[5], bmap[2], keypoints[5], keypoints[2], view_deg
        )

    # 3. Head orientation (Neck 1 -> Nose/Head 0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[1], bmap[0], keypoints[1], keypoints[0], view_deg, -1.0)

    # 4. Arms: Right (2->3->4), Left (5->6->7) with unit depth signs for exact 2D projection
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[2], bmap[3], keypoints[2], keypoints[3], view_deg, 1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[3], bmap[4], keypoints[3], keypoints[4], view_deg, -1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[5], bmap[6], keypoints[5], keypoints[6], view_deg, 1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[6], bmap[7], keypoints[6], keypoints[7], view_deg, -1.0)

    # 5. Legs: Right (8->9->10), Left (11->12->13) with forward-knee depth sign
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[8], bmap[9], keypoints[8], keypoints[9], view_deg, -1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[9], bmap[10], keypoints[9], keypoints[10], view_deg, 1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[11], bmap[12], keypoints[11], keypoints[12], view_deg, -1.0)
    _orient_bone_to_2d_segment(rig, local_q, local_p, bmap[12], bmap[13], keypoints[12], keypoints[13], view_deg, 1.0)

    # Measure mean 2D reprojection error over visible core joints (0..13)
    var fk_final = compute_fk(rig, local_q, local_p)
    var pred = project_rig_to_openpose_18(rig, fk_final[1], view_deg)
    var err_sum = 0.0
    var matched = 0
    for i in range(14):
        if keypoints[i].conf > 0.2:
            var dx = pred[i].x - keypoints[i].x
            var dy = pred[i].y - keypoints[i].y
            err_sum += sqrt(dx * dx + dy * dy)
            matched += 1
    var mean_err = err_sum / Float64(matched) if matched > 0 else 1.0
    return OpenPoseFitResult(local_q^, local_p^, mean_err, matched)


# =============================================================================
# 6. 7 Built-in Ninja Presets + SquatPinTest + Baker + Binary .glb + Foot-Slide Audit
# =============================================================================


def build_ninja_preset_clip(rig: NekoRig, name: String) -> NekoClip:
    """Builds one of the 7 built-in Ninja moves (`Idle`, `Walk`, `Run`, `Slash`, `Backflip`, `Count`, `Greeting`)
    or the `SquatPinTest` 0.35 m deep crouch foot-pin stress test.
    """
    var n = rig.bone_count()
    var hips = rig.find_bone_by_slot("hips")
    var spine = rig.find_bone_by_slot("spine")
    var chest = rig.find_bone_by_slot("chest")
    var head = rig.find_bone_by_slot("head")
    var l_arm = rig.find_bone_by_slot("left:upperArm")
    var l_fore = rig.find_bone_by_slot("left:lowerArm")
    var r_arm = rig.find_bone_by_slot("right:upperArm")
    var r_fore = rig.find_bone_by_slot("right:lowerArm")
    var l_leg = rig.find_bone_by_slot("left:upperLeg")
    var l_knee = rig.find_bone_by_slot("left:lowerLeg")
    var r_leg = rig.find_bone_by_slot("right:upperLeg")
    var r_knee = rig.find_bone_by_slot("right:lowerLeg")
    var l_foot_pos = rig.bones[rig.find_bone_by_slot("left:foot")].world_rest_pos
    var r_foot_pos = rig.bones[rig.find_bone_by_slot("right:foot")].world_rest_pos
    var hip_rest = rig.bones[hips].rest_pos

    if name == "SquatPinTest":
        var c = NekoClip("SquatPinTest", n, 30, 30, True)
        # Deep 0.35 m crouch + lateral hip sway with both feet pinned [0, 30] and lock_rot=True
        c.set_key(hips, 0, Quatn.identity(), hip_rest, True, "smooth")
        c.set_key(hips, 8, Quatn.from_euler_pyr(10.0, 8.0, 0.0), hip_rest + Vec3n(0.06, -0.22, -0.04), True, "smooth")
        c.set_key(hips, 15, Quatn.from_euler_pyr(16.0, 0.0, 0.0), hip_rest + Vec3n(0.0, -0.35, -0.06), True, "smooth")
        c.set_key(hips, 23, Quatn.from_euler_pyr(10.0, -8.0, 0.0), hip_rest + Vec3n(-0.06, -0.22, -0.04), True, "smooth")
        c.set_key(hips, 30, Quatn.identity(), hip_rest, True, "smooth")
        c.set_rot_key(spine, 0, Quatn.identity())
        c.set_rot_key(spine, 15, Quatn.from_euler_pyr(12.0, 0.0, 0.0))
        c.set_rot_key(spine, 30, Quatn.identity())
        c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(0.0, 0.0, -35.0))
        c.set_rot_key(l_arm, 15, Quatn.from_euler_pyr(40.0, 20.0, -25.0))
        c.set_rot_key(l_arm, 30, Quatn.from_euler_pyr(0.0, 0.0, -35.0))
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(0.0, 0.0, 35.0))
        c.set_rot_key(r_arm, 15, Quatn.from_euler_pyr(40.0, -20.0, 25.0))
        c.set_rot_key(r_arm, 30, Quatn.from_euler_pyr(0.0, 0.0, 35.0))
        c.add_pin(LimbPin("pin_lf", "leftFoot", 0, 30, l_foot_pos, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("pin_rf", "rightFoot", 0, 30, r_foot_pos, Quatn.identity(), True, 0))
        return c^

    if name == "Slash":
        var c = NekoClip("Slash", n, 30, 32, False)
        c.set_key(hips, 0, Quatn.from_euler_pyr(5.0, -10.0, 0.0), hip_rest + Vec3n(0.0, -0.08, 0.0), True, "smooth")
        c.set_key(hips, 8, Quatn.from_euler_pyr(8.0, -30.0, 0.0), hip_rest + Vec3n(-0.04, -0.14, -0.02), True, "in")
        c.set_key(hips, 14, Quatn.from_euler_pyr(18.0, 32.0, 0.0), hip_rest + Vec3n(0.05, -0.18, 0.05), True, "out")
        c.set_key(hips, 24, Quatn.from_euler_pyr(10.0, 14.0, 0.0), hip_rest + Vec3n(0.02, -0.10, 0.02), True, "smooth")
        c.set_key(hips, 32, Quatn.from_euler_pyr(5.0, -10.0, 0.0), hip_rest + Vec3n(0.0, -0.08, 0.0), True, "smooth")
        c.set_rot_key(chest, 0, Quatn.from_euler_pyr(6.0, -12.0, 0.0))
        c.set_rot_key(chest, 8, Quatn.from_euler_pyr(-8.0, -40.0, 0.0))
        c.set_rot_key(chest, 14, Quatn.from_euler_pyr(22.0, 45.0, -10.0))
        c.set_rot_key(chest, 32, Quatn.from_euler_pyr(6.0, -12.0, 0.0))
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(20.0, -15.0, 40.0))
        c.set_rot_key(r_arm, 8, Quatn.from_euler_pyr(-60.0, -40.0, 75.0))
        c.set_rot_key(r_arm, 14, Quatn.from_euler_pyr(55.0, 50.0, 15.0))
        c.set_rot_key(r_arm, 22, Quatn.from_euler_pyr(25.0, 20.0, 30.0))
        c.set_rot_key(r_arm, 32, Quatn.from_euler_pyr(20.0, -15.0, 40.0))
        c.set_rot_key(r_fore, 0, Quatn.from_euler_pyr(35.0, 0.0, 0.0))
        c.set_rot_key(r_fore, 14, Quatn.from_euler_pyr(10.0, 0.0, 0.0))
        c.set_rot_key(r_fore, 32, Quatn.from_euler_pyr(35.0, 0.0, 0.0))
        c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(15.0, 15.0, -40.0))
        c.set_rot_key(l_arm, 20, Quatn.from_euler_pyr(35.0, -20.0, -25.0))
        c.set_rot_key(l_arm, 32, Quatn.from_euler_pyr(15.0, 15.0, -40.0))
        c.add_pin(LimbPin("slash_lf", "leftFoot", 0, 32, l_foot_pos, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("slash_rf", "rightFoot", 0, 32, r_foot_pos, Quatn.identity(), True, 0))
        # Prop handoff: sword on spine -> rightHand at frame 4 -> leftHand at frame 20
        c.add_hold(PropHold("sword", 0, "spine", Vec3n(0.0, 0.12, -0.14), Vec3n(0.0, 0.0, 35.0)))
        c.add_hold(PropHold("sword", 4, "rightHand", Vec3n(0.0, -0.02, 0.06), Vec3n(80.0, 0.0, 0.0)))
        c.add_hold(PropHold("sword", 20, "leftHand", Vec3n(0.0, -0.02, 0.06), Vec3n(-75.0, 180.0, 0.0)))
        return c^

    if name == "Walk":
        var c = NekoClip("Walk", n, 30, 30, True)
        c.set_key(hips, 0, Quatn.from_euler_pyr(4.0, 6.0, 0.0), hip_rest + Vec3n(0.0, -0.04, 0.0), True)
        c.set_key(hips, 8, Quatn.from_euler_pyr(4.0, 0.0, 2.0), hip_rest + Vec3n(0.02, -0.01, 0.0), True)
        c.set_key(hips, 15, Quatn.from_euler_pyr(4.0, -6.0, 0.0), hip_rest + Vec3n(0.0, -0.04, 0.0), True)
        c.set_key(hips, 23, Quatn.from_euler_pyr(4.0, 0.0, -2.0), hip_rest + Vec3n(-0.02, -0.01, 0.0), True)
        c.set_key(hips, 30, Quatn.from_euler_pyr(4.0, 6.0, 0.0), hip_rest + Vec3n(0.0, -0.04, 0.0), True)
        c.set_rot_key(l_leg, 0, Quatn.from_euler_pyr(-22.0, 0.0, 0.0))
        c.set_rot_key(l_leg, 15, Quatn.from_euler_pyr(20.0, 0.0, 0.0))
        c.set_rot_key(l_leg, 30, Quatn.from_euler_pyr(-22.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 0, Quatn.from_euler_pyr(12.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 22, Quatn.from_euler_pyr(45.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 30, Quatn.from_euler_pyr(12.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 0, Quatn.from_euler_pyr(20.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 15, Quatn.from_euler_pyr(-22.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 30, Quatn.from_euler_pyr(20.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 0, Quatn.from_euler_pyr(15.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 8, Quatn.from_euler_pyr(45.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 30, Quatn.from_euler_pyr(15.0, 0.0, 0.0))
        c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(20.0, 0.0, -55.0))
        c.set_rot_key(l_arm, 15, Quatn.from_euler_pyr(-20.0, 0.0, -55.0))
        c.set_rot_key(l_arm, 30, Quatn.from_euler_pyr(20.0, 0.0, -55.0))
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(-20.0, 0.0, 55.0))
        c.set_rot_key(r_arm, 15, Quatn.from_euler_pyr(20.0, 0.0, 55.0))
        c.set_rot_key(r_arm, 30, Quatn.from_euler_pyr(-20.0, 0.0, 55.0))
        c.add_pin(LimbPin("walk_lf", "leftFoot", 2, 13, l_foot_pos, Quatn.identity(), True, 2))
        c.add_pin(LimbPin("walk_rf", "rightFoot", 17, 28, r_foot_pos, Quatn.identity(), True, 2))
        return c^

    if name == "Run":
        var c = NekoClip("Run", n, 30, 20, True)
        c.set_key(hips, 0, Quatn.from_euler_pyr(18.0, 10.0, 0.0), hip_rest + Vec3n(0.0, -0.09, 0.0), True)
        c.set_key(hips, 5, Quatn.from_euler_pyr(18.0, 0.0, 0.0), hip_rest + Vec3n(0.0, 0.03, 0.0), True)
        c.set_key(hips, 10, Quatn.from_euler_pyr(18.0, -10.0, 0.0), hip_rest + Vec3n(0.0, -0.09, 0.0), True)
        c.set_key(hips, 15, Quatn.from_euler_pyr(18.0, 0.0, 0.0), hip_rest + Vec3n(0.0, 0.03, 0.0), True)
        c.set_key(hips, 20, Quatn.from_euler_pyr(18.0, 10.0, 0.0), hip_rest + Vec3n(0.0, -0.09, 0.0), True)
        c.set_rot_key(l_leg, 0, Quatn.from_euler_pyr(-48.0, 0.0, 0.0))
        c.set_rot_key(l_leg, 10, Quatn.from_euler_pyr(35.0, 0.0, 0.0))
        c.set_rot_key(l_leg, 20, Quatn.from_euler_pyr(-48.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 0, Quatn.from_euler_pyr(75.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 10, Quatn.from_euler_pyr(25.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 20, Quatn.from_euler_pyr(75.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 0, Quatn.from_euler_pyr(35.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 10, Quatn.from_euler_pyr(-48.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 20, Quatn.from_euler_pyr(35.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 0, Quatn.from_euler_pyr(25.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 10, Quatn.from_euler_pyr(75.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 20, Quatn.from_euler_pyr(25.0, 0.0, 0.0))
        c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(45.0, 0.0, -50.0))
        c.set_rot_key(l_arm, 10, Quatn.from_euler_pyr(-40.0, 0.0, -50.0))
        c.set_rot_key(l_arm, 20, Quatn.from_euler_pyr(45.0, 0.0, -50.0))
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(-40.0, 0.0, 50.0))
        c.set_rot_key(r_arm, 10, Quatn.from_euler_pyr(45.0, 0.0, 50.0))
        c.set_rot_key(r_arm, 20, Quatn.from_euler_pyr(-40.0, 0.0, 50.0))
        c.set_rot_key(l_fore, 0, Quatn.from_euler_pyr(65.0, 0.0, 0.0))
        c.set_rot_key(r_fore, 0, Quatn.from_euler_pyr(65.0, 0.0, 0.0))
        return c^

    if name == "Backflip":
        var c = NekoClip("Backflip", n, 30, 36, False)
        c.set_key(hips, 0, Quatn.identity(), hip_rest, True, "smooth")
        c.set_key(hips, 6, Quatn.from_euler_pyr(18.0, 0.0, 0.0), hip_rest + Vec3n(0.0, -0.26, 0.0), True, "in")
        c.set_key(hips, 12, Quatn.from_euler_pyr(-90.0, 0.0, 0.0), hip_rest + Vec3n(0.0, 0.55, -0.15), True, "linear")
        c.set_key(hips, 18, Quatn.from_euler_pyr(-180.0, 0.0, 0.0), hip_rest + Vec3n(0.0, 0.92, -0.35), True, "linear")
        c.set_key(hips, 24, Quatn.from_euler_pyr(-270.0, 0.0, 0.0), hip_rest + Vec3n(0.0, 0.50, -0.55), True, "linear")
        c.set_key(hips, 30, Quatn.from_euler_pyr(12.0, 0.0, 0.0), hip_rest + Vec3n(0.0, -0.22, -0.70), True, "out")
        c.set_key(hips, 36, Quatn.identity(), hip_rest + Vec3n(0.0, 0.0, -0.70), True, "smooth")
        c.set_rot_key(l_leg, 18, Quatn.from_euler_pyr(-80.0, 0.0, 0.0))
        c.set_rot_key(l_knee, 18, Quatn.from_euler_pyr(110.0, 0.0, 0.0))
        c.set_rot_key(r_leg, 18, Quatn.from_euler_pyr(-80.0, 0.0, 0.0))
        c.set_rot_key(r_knee, 18, Quatn.from_euler_pyr(110.0, 0.0, 0.0))
        c.set_rot_key(l_leg, 30, Quatn.identity())
        c.set_rot_key(l_knee, 30, Quatn.identity())
        c.set_rot_key(r_leg, 30, Quatn.identity())
        c.set_rot_key(r_knee, 30, Quatn.identity())
        c.add_pin(LimbPin("bf_lf_start", "leftFoot", 0, 6, l_foot_pos, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("bf_rf_start", "rightFoot", 0, 6, r_foot_pos, Quatn.identity(), True, 0))
        var land_off = Vec3n(0.0, 0.0, -0.70)
        c.add_pin(LimbPin("bf_lf_land", "leftFoot", 30, 36, l_foot_pos + land_off, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("bf_rf_land", "rightFoot", 30, 36, r_foot_pos + land_off, Quatn.identity(), True, 0))
        return c^

    if name == "Count":
        var c = NekoClip("Count", n, 30, 48, False)
        c.set_key(hips, 0, Quatn.identity(), hip_rest + Vec3n(0.0, -0.04, 0.0), True)
        c.set_key(hips, 48, Quatn.identity(), hip_rest + Vec3n(0.0, -0.04, 0.0), True)
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(30.0, 20.0, 30.0))
        c.set_rot_key(r_arm, 12, Quatn.from_euler_pyr(45.0, 15.0, 25.0))
        c.set_rot_key(r_arm, 24, Quatn.from_euler_pyr(50.0, 5.0, 20.0))
        c.set_rot_key(r_arm, 36, Quatn.from_euler_pyr(55.0, -5.0, 15.0))
        c.set_rot_key(r_arm, 48, Quatn.from_euler_pyr(30.0, 20.0, 30.0))
        c.set_rot_key(head, 0, Quatn.identity())
        c.set_rot_key(head, 12, Quatn.from_euler_pyr(10.0, -5.0, 0.0))
        c.set_rot_key(head, 24, Quatn.from_euler_pyr(12.0, 0.0, 0.0))
        c.set_rot_key(head, 36, Quatn.from_euler_pyr(10.0, 5.0, 0.0))
        c.set_rot_key(head, 48, Quatn.identity())
        c.add_pin(LimbPin("cnt_lf", "leftFoot", 0, 48, l_foot_pos, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("cnt_rf", "rightFoot", 0, 48, r_foot_pos, Quatn.identity(), True, 0))
        return c^

    if name == "Greeting":
        var c = NekoClip("Greeting", n, 30, 40, False)
        c.set_key(hips, 0, Quatn.identity(), hip_rest + Vec3n(0.0, -0.03, 0.0), True)
        c.set_key(hips, 20, Quatn.from_euler_pyr(10.0, 0.0, 0.0), hip_rest + Vec3n(0.0, -0.06, -0.02), True)
        c.set_key(hips, 40, Quatn.identity(), hip_rest + Vec3n(0.0, -0.03, 0.0), True)
        c.set_rot_key(spine, 0, Quatn.identity())
        c.set_rot_key(spine, 20, Quatn.from_euler_pyr(24.0, 0.0, 0.0))
        c.set_rot_key(spine, 40, Quatn.identity())
        c.set_rot_key(chest, 0, Quatn.identity())
        c.set_rot_key(chest, 20, Quatn.from_euler_pyr(18.0, 0.0, 0.0))
        c.set_rot_key(chest, 40, Quatn.identity())
        c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(10.0, 0.0, -50.0))
        c.set_rot_key(l_arm, 20, Quatn.from_euler_pyr(40.0, -25.0, -35.0))
        c.set_rot_key(l_arm, 40, Quatn.from_euler_pyr(10.0, 0.0, -50.0))
        c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(10.0, 0.0, 50.0))
        c.set_rot_key(r_arm, 20, Quatn.from_euler_pyr(40.0, 25.0, 35.0))
        c.set_rot_key(r_arm, 40, Quatn.from_euler_pyr(10.0, 0.0, 50.0))
        c.add_pin(LimbPin("greet_lf", "leftFoot", 0, 40, l_foot_pos, Quatn.identity(), True, 0))
        c.add_pin(LimbPin("greet_rf", "rightFoot", 0, 40, r_foot_pos, Quatn.identity(), True, 0))
        return c^

    # Default: "Idle"
    var c = NekoClip("Idle", n, 30, 60, True)
    c.set_key(hips, 0, Quatn.identity(), hip_rest + Vec3n(0.0, -0.04, 0.0), True, "smooth")
    c.set_key(hips, 30, Quatn.from_euler_pyr(2.0, 2.0, 0.0), hip_rest + Vec3n(0.01, -0.06, 0.0), True, "smooth")
    c.set_key(hips, 60, Quatn.identity(), hip_rest + Vec3n(0.0, -0.04, 0.0), True, "smooth")
    c.set_rot_key(chest, 0, Quatn.from_euler_pyr(3.0, 0.0, 0.0))
    c.set_rot_key(chest, 30, Quatn.from_euler_pyr(-2.0, 0.0, 0.0))
    c.set_rot_key(chest, 60, Quatn.from_euler_pyr(3.0, 0.0, 0.0))
    c.set_rot_key(l_arm, 0, Quatn.from_euler_pyr(12.0, 10.0, -52.0))
    c.set_rot_key(l_arm, 30, Quatn.from_euler_pyr(15.0, 12.0, -48.0))
    c.set_rot_key(l_arm, 60, Quatn.from_euler_pyr(12.0, 10.0, -52.0))
    c.set_rot_key(r_arm, 0, Quatn.from_euler_pyr(12.0, -10.0, 52.0))
    c.set_rot_key(r_arm, 30, Quatn.from_euler_pyr(15.0, -12.0, 48.0))
    c.set_rot_key(r_arm, 60, Quatn.from_euler_pyr(12.0, -10.0, 52.0))
    c.add_pin(LimbPin("idle_lf", "leftFoot", 0, 60, l_foot_pos, Quatn.identity(), True, 0))
    c.add_pin(LimbPin("idle_rf", "rightFoot", 0, 60, r_foot_pos, Quatn.identity(), True, 0))
    return c^


struct BakedClipData(Copyable, Movable):
    var name: String
    var fps: Int
    var frame_count: Int
    var bone_count: Int
    var local_q: List[Quatn]
    var local_p: List[Vec3n]
    var world_q: List[Quatn]
    var world_p: List[Vec3n]
    var quat_flips_fixed: Int
    var nan_count: Int

    def __init__(out self, name: String, fps: Int, frame_count: Int, bone_count: Int):
        self.name = name
        self.fps = fps
        self.frame_count = frame_count
        self.bone_count = bone_count
        var total = frame_count * bone_count
        self.local_q = List[Quatn](capacity=total)
        self.local_p = List[Vec3n](capacity=total)
        self.world_q = List[Quatn](capacity=total)
        self.world_p = List[Vec3n](capacity=total)
        self.quat_flips_fixed = 0
        self.nan_count = 0


def bake_clip_with_continuity(rig: NekoRig, clip: NekoClip) -> BakedClipData:
    """Samples every frame `0..clip.length` and enforces quaternion double-cover sign continuity."""
    var frame_count = clip.length + 1
    var bone_count = rig.bone_count()
    var baked = BakedClipData(clip.name, clip.fps, frame_count, bone_count)

    for f in range(frame_count):
        var pose = evaluate_clip_pose(rig, clip, Float64(f))
        for b in range(bone_count):
            var q = pose.local_q[b].normalized()
            if f > 0:
                var prev_q = baked.local_q[(f - 1) * bone_count + b]
                if prev_q.dot(q) < 0.0:
                    q = q.neg()
                    baked.quat_flips_fixed += 1
            var lp = pose.local_p[b]
            var wq = pose.world_q[b]
            var wp = pose.world_p[b]
            if not (q.is_finite() and lp.is_finite() and wq.is_finite() and wp.is_finite()):
                baked.nan_count += 1
            baked.local_q.append(q)
            baked.local_p.append(lp)
            baked.world_q.append(wq)
            baked.world_p.append(wp)
    return baked^


def _append_u32_le(mut buf: List[UInt8], val: UInt32):
    buf.append(UInt8(val & UInt32(0xFF)))
    buf.append(UInt8((val >> 8) & UInt32(0xFF)))
    buf.append(UInt8((val >> 16) & UInt32(0xFF)))
    buf.append(UInt8((val >> 24) & UInt32(0xFF)))


def _append_f32_le(mut buf: List[UInt8], val: Float64):
    var bits = bitcast[DType.uint32](Float32(val))
    _append_u32_le(buf, bits)


def _fmt_f64(val: Float64, decimals: Int = 5) -> String:
    if not isfinite(val):
        return "0.0"
    var neg = val < 0.0
    var av = -val if neg else val
    var scale = 1.0
    for _ in range(decimals):
        scale *= 10.0
    var scaled = Int(floor(av * scale + 0.5))
    var int_scale = Int(scale)
    var whole = scaled // int_scale
    var frac = scaled % int_scale
    var s = String("-") if neg and (whole > 0 or frac > 0) else String("")
    s += String(whole)
    s += "."
    var div = int_scale // 10
    while div >= 1:
        var digit = (frac // div) % 10
        s += String(digit)
        div = div // 10
    return s


def export_baked_clip_glb(rig: NekoRig, clip: NekoClip) -> List[UInt8]:
    """Emits a valid binary glTF 2.0 (.glb) file with skeleton nodes, animation samplers/channels,
    and 4-byte-aligned JSON + BIN float32 buffers.
    """
    var baked = bake_clip_with_continuity(rig, clip)
    var fc = baked.frame_count
    var bc = baked.bone_count
    var fps_f = Float64(clip.fps if clip.fps > 0 else 30)
    var duration = Float64(fc - 1) / fps_f if fc > 1 else 0.0

    # Build BIN buffer:
    #   [0]: timestamps (fc * 4 B)
    #   [1..bc]: per-bone rotation tracks (fc * 16 B each)
    #   [bc+1]: root translation track (fc * 12 B)
    var bin_data = List[UInt8]()
    var time_offset = 0
    for f in range(fc):
        _append_f32_le(bin_data, Float64(f) / fps_f)
    var time_len = len(bin_data) - time_offset

    var rot_offsets = List[Int](capacity=bc)
    var rot_len = fc * 16
    for b in range(bc):
        rot_offsets.append(len(bin_data))
        for f in range(fc):
            var q = baked.local_q[f * bc + b]
            _append_f32_le(bin_data, q.x)
            _append_f32_le(bin_data, q.y)
            _append_f32_le(bin_data, q.z)
            _append_f32_le(bin_data, q.w)

    var trans_offset = len(bin_data)
    var trans_len = fc * 12
    for f in range(fc):
        var p = baked.local_p[f * bc + 0]
        _append_f32_le(bin_data, p.x)
        _append_f32_le(bin_data, p.y)
        _append_f32_le(bin_data, p.z)

    # Pad BIN payload to 4-byte alignment
    while len(bin_data) % 4 != 0:
        bin_data.append(UInt8(0))
    var bin_len = len(bin_data)

    # Build glTF 2.0 JSON chunk
    var js = String('{"asset":{"version":"2.0","generator":"Flint Neko-Animator Pure-Mojo 1.3"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[')
    for b in range(bc):
        if b > 0:
            js += ","
        var bone = rig.bones[b].copy()
        js += '{"name":' + json_quote(bone.name)
        # Collect direct children
        var child_str = String("")
        var ccount = 0
        for ch in range(bc):
            if rig.bones[ch].parent == b:
                if ccount > 0:
                    child_str += ","
                child_str += String(ch)
                ccount += 1
        if ccount > 0:
            js += ',"children":[' + child_str + "]"
        js += ',"translation":[' + _fmt_f64(bone.rest_pos.x, 5) + "," + _fmt_f64(bone.rest_pos.y, 5) + "," + _fmt_f64(bone.rest_pos.z, 5) + "]"
        js += ',"rotation":[' + _fmt_f64(bone.rest_rot.x, 5) + "," + _fmt_f64(bone.rest_rot.y, 5) + "," + _fmt_f64(bone.rest_rot.z, 5) + "," + _fmt_f64(bone.rest_rot.w, 5) + "]}"
    js += '],"buffers":[{"byteLength":' + String(bin_len) + '}],"bufferViews":['
    # View 0: time
    js += '{"buffer":0,"byteOffset":' + String(time_offset) + ',"byteLength":' + String(time_len) + "}"
    # Views 1..bc: rotations
    for b in range(bc):
        js += ',{"buffer":0,"byteOffset":' + String(rot_offsets[b]) + ',"byteLength":' + String(rot_len) + "}"
    # View bc+1: root translation
    js += ',{"buffer":0,"byteOffset":' + String(trans_offset) + ',"byteLength":' + String(trans_len) + "}"

    js += '],"accessors":['
    # Accessor 0: time
    js += '{"bufferView":0,"componentType":5126,"count":' + String(fc) + ',"type":"SCALAR","min":[0.0],"max":[' + _fmt_f64(duration, 5) + "]}"
    for b in range(bc):
        js += ',{"bufferView":' + String(b + 1) + ',"componentType":5126,"count":' + String(fc) + ',"type":"VEC4"}'
    js += ',{"bufferView":' + String(bc + 1) + ',"componentType":5126,"count":' + String(fc) + ',"type":"VEC3"}'

    js += '],"animations":[{"name":' + json_quote(clip.name) + ',"samplers":['
    for b in range(bc):
        if b > 0:
            js += ","
        js += '{"input":0,"output":' + String(b + 1) + ',"interpolation":"LINEAR"}'
    js += ',{"input":0,"output":' + String(bc + 1) + ',"interpolation":"LINEAR"}'
    js += '],"channels":['
    for b in range(bc):
        if b > 0:
            js += ","
        js += '{"sampler":' + String(b) + ',"target":{"node":' + String(b) + ',"path":"rotation"}}'
    js += ',{"sampler":' + String(bc) + ',"target":{"node":0,"path":"translation"}}'
    js += "]}]}"

    var json_bytes = List[UInt8](capacity=js.byte_length() + 4)
    for b in js.as_bytes():
        json_bytes.append(b)
    while len(json_bytes) % 4 != 0:
        json_bytes.append(UInt8(32))  # ASCII space padding per glTF 2.0 spec
    var json_len = len(json_bytes)

    var total_len = 12 + 8 + json_len + 8 + bin_len
    var glb = List[UInt8](capacity=total_len)
    # 12-byte GLB header
    _append_u32_le(glb, GLB_MAGIC)
    _append_u32_le(glb, GLB_VERSION)
    _append_u32_le(glb, UInt32(total_len))
    # JSON chunk header + payload
    _append_u32_le(glb, UInt32(json_len))
    _append_u32_le(glb, GLB_CHUNK_JSON)
    for i in range(json_len):
        glb.append(json_bytes[i])
    # BIN chunk header + payload
    _append_u32_le(glb, UInt32(bin_len))
    _append_u32_le(glb, GLB_CHUNK_BIN)
    for i in range(bin_len):
        glb.append(bin_data[i])
    return glb^


struct FootSlideReport(Copyable, Movable):
    var clip_name: String
    var max_slide_mm: Float64
    var mean_slide_mm: Float64
    var quat_flips_fixed: Int
    var pin_frames_checked: Int
    var nan_count: Int
    var passed: Bool

    def __init__(
        out self,
        clip_name: String,
        max_slide_mm: Float64,
        mean_slide_mm: Float64,
        quat_flips_fixed: Int,
        pin_frames_checked: Int,
        nan_count: Int,
        passed: Bool,
    ):
        self.clip_name = clip_name
        self.max_slide_mm = max_slide_mm
        self.mean_slide_mm = mean_slide_mm
        self.quat_flips_fixed = quat_flips_fixed
        self.pin_frames_checked = pin_frames_checked
        self.nan_count = nan_count
        self.passed = passed


def audit_foot_slide(rig: NekoRig, clip: NekoClip) -> FootSlideReport:
    """Bakes the clip and measures peak & mean world-space drift across all fully-pinned frames `[start+ease, end-ease)`."""
    var baked = bake_clip_with_continuity(rig, clip)
    var bc = baked.bone_count
    var max_mm = 0.0
    var sum_mm = 0.0
    var checked = 0

    for p_idx in range(len(clip.pins)):
        var pin = clip.pins[p_idx].copy()
        var limb_idx = rig.find_limb(pin.limb)
        if limb_idx < 0:
            continue
        var end_bone = rig.limbs[limb_idx].end
        var f_start = max(0, pin.start + pin.ease_frames)
        var f_end = baked.frame_count if pin.end < 0 else min(baked.frame_count, pin.end - pin.ease_frames)
        for f in range(f_start, f_end):
            var wp = baked.world_p[f * bc + end_bone]
            var drift_mm = wp.dist(pin.pos) * 1000.0
            if drift_mm > max_mm:
                max_mm = drift_mm
            sum_mm += drift_mm
            checked += 1

    var mean_mm = sum_mm / Float64(checked) if checked > 0 else 0.0
    var ok = (max_mm < 0.1) and (baked.nan_count == 0)
    return FootSlideReport(
        clip.name,
        max_mm,
        mean_mm,
        baked.quat_flips_fixed,
        checked,
        baked.nan_count,
        ok,
    )


# =============================================================================
# 7. Character-POV Agent / MCP Command Session & High-Level CLI Runners
# =============================================================================


def _str_to_bytes(s: String) -> List[UInt8]:
    var sb = s.as_bytes()
    var out = List[UInt8](capacity=len(sb))
    for i in range(len(sb)):
        out.append(sb[i])
    return out^


def _read_u32_le(data: List[UInt8], offset: Int) -> UInt32:
    if offset < 0 or offset + 4 > len(data):
        return UInt32(0)
    return (
        UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
    )


def _json_vec3(doc: JsonDocument, node: Int, fallback: Vec3n) -> Vec3n:
    if node < 0 or doc.array_size(node) < 3:
        return fallback
    return Vec3n(
        doc.number(doc.at(node, 0), fallback.x),
        doc.number(doc.at(node, 1), fallback.y),
        doc.number(doc.at(node, 2), fallback.z),
    )


struct NekoAnimAgentSession(Copyable, Movable):
    """Stateful character-POV MCP/agent editing session with dirty/overwrite safety guards."""

    var rig: NekoRig
    var clip: NekoClip
    var current_frame: Int
    var dirty: Bool
    var call_count: Int

    def __init__(out self):
        self.rig = make_ninja_rig()
        self.clip = build_ninja_preset_clip(self.rig, "Idle")
        self.current_frame = 0
        self.dirty = False
        self.call_count = 0

    def call(mut self, cmd: String, params_json: String = "{}") -> String:
        self.call_count += 1
        var raw = params_json if params_json.byte_length() > 0 else String("{}")
        var doc = parse_json(_str_to_bytes(raw))
        if not doc.valid:
            return '{"ok":false,"error":"invalid_json","message":"Malformed JSON parameters"}'
        var root = doc.root

        if cmd == "status":
            return (
                '{"ok":true,"rig":' + json_quote(self.rig.name)
                + ',"bones":' + String(self.rig.bone_count())
                + ',"clip":' + json_quote(self.clip.name)
                + ',"fps":' + String(self.clip.fps)
                + ',"length":' + String(self.clip.length)
                + ',"pins":' + String(len(self.clip.pins))
                + ',"holds":' + String(len(self.clip.holds))
                + ',"frame":' + String(self.current_frame)
                + ',"dirty":' + ("true" if self.dirty else "false")
                + "}"
            )

        if cmd == "preset" or cmd == "load" or cmd == "reset":
            var discard = doc.boolean(doc.object_get(root, "discard"), False)
            if self.dirty and not discard:
                return '{"ok":false,"error":"dirty_unsaved","message":"Unsaved edits present; pass discard=true to replace clip"}'
            var name = doc.text(doc.object_get(root, "name"), "Idle")
            self.clip = build_ninja_preset_clip(self.rig, name)
            self.current_frame = 0
            self.dirty = False
            return (
                '{"ok":true,"clip":' + json_quote(self.clip.name)
                + ',"length":' + String(self.clip.length)
                + ',"pins":' + String(len(self.clip.pins))
                + ',"dirty":false}'
            )

        if cmd == "turn":
            var bone_ref = doc.text(doc.object_get(root, "bone"), "hips")
            var b_idx = self.rig.resolve_bone(bone_ref)
            if b_idx < 0:
                return '{"ok":false,"error":"unknown_bone","bone":' + json_quote(bone_ref) + "}"
            var frame = doc.integer(doc.object_get(root, "frame"), self.current_frame)
            var pitch = doc.number(doc.object_get(root, "pitch"), 0.0)
            var yaw = doc.number(doc.object_get(root, "yaw"), 0.0)
            var roll = doc.number(doc.object_get(root, "roll"), 0.0)
            var ease = doc.text(doc.object_get(root, "ease"), "auto")
            var q = Quatn.from_euler_pyr(pitch, yaw, roll)
            var pose_now = evaluate_clip_pose(self.rig, self.clip, Float64(frame))
            var is_root = b_idx == 0
            self.clip.set_key(b_idx, frame, q, pose_now.local_p[b_idx], is_root, ease)
            self.current_frame = frame
            self.dirty = True
            return (
                '{"ok":true,"cmd":"turn","bone":' + json_quote(self.rig.bones[b_idx].name)
                + ',"frame":' + String(frame)
                + ',"dirty":true}'
            )

        if cmd == "pin":
            var limb = doc.text(doc.object_get(root, "limb"), "leftFoot")
            var limb_idx = self.rig.find_limb(limb)
            if limb_idx < 0:
                return '{"ok":false,"error":"unknown_limb","limb":' + json_quote(limb) + "}"
            var start = doc.integer(doc.object_get(root, "start"), self.current_frame)
            var end = doc.integer(doc.object_get(root, "end"), -1)
            var ease_frames = doc.integer(doc.object_get(root, "ease_frames"), 0)
            var lock_rot = doc.boolean(doc.object_get(root, "lock_rot"), True)
            var pin_id = doc.text(doc.object_get(root, "id"), "pin_" + limb + "_" + String(start))
            var pose_at_start = evaluate_clip_pose(self.rig, self.clip, Float64(start))
            var end_bone = self.rig.limbs[limb_idx].end
            var default_pos = pose_at_start.world_p[end_bone]
            var pos = _json_vec3(doc, doc.object_get(root, "pos"), default_pos)
            var rot = pose_at_start.world_q[end_bone]
            self.clip.add_pin(LimbPin(pin_id, limb, start, end, pos, rot, lock_rot, ease_frames))
            self.dirty = True
            return (
                '{"ok":true,"cmd":"pin","id":' + json_quote(pin_id)
                + ',"limb":' + json_quote(limb)
                + ',"pins":' + String(len(self.clip.pins))
                + ',"dirty":true}'
            )

        if cmd == "unpin":
            var target = doc.text(doc.object_get(root, "id"), "")
            if target.byte_length() == 0:
                target = doc.text(doc.object_get(root, "limb"), "")
            var removed = self.clip.remove_pin(target)
            if removed > 0:
                self.dirty = True
            return (
                '{"ok":true,"cmd":"unpin","removed":' + String(removed)
                + ',"pins":' + String(len(self.clip.pins))
                + ',"dirty":' + ("true" if self.dirty else "false")
                + "}"
            )

        if cmd == "tween":
            var frame = doc.integer(doc.object_get(root, "frame"), self.current_frame)
            var ratio = doc.number(doc.object_get(root, "ratio"), 0.5)
            tween_pose(self.clip, frame, ratio)
            self.current_frame = frame
            self.dirty = True
            return (
                '{"ok":true,"cmd":"tween","frame":' + String(frame)
                + ',"ratio":' + _fmt_f64(ratio, 3)
                + ',"dirty":true}'
            )

        if cmd == "over_edit":
            var bone_ref = doc.text(doc.object_get(root, "bone"), "chest")
            var b_idx = self.rig.resolve_bone(bone_ref)
            if b_idx < 0:
                return '{"ok":false,"error":"unknown_bone","bone":' + json_quote(bone_ref) + "}"
            var start_f = doc.integer(doc.object_get(root, "start"), 0)
            var end_f = doc.integer(doc.object_get(root, "end"), self.clip.length)
            var fade = doc.integer(doc.object_get(root, "fade"), 4)
            var hold_mode = doc.boolean(doc.object_get(root, "hold"), False)
            var pitch = doc.number(doc.object_get(root, "pitch"), 0.0)
            var yaw = doc.number(doc.object_get(root, "yaw"), 0.0)
            var roll = doc.number(doc.object_get(root, "roll"), 0.0)
            apply_over_range_edit(
                self.clip,
                b_idx,
                Quatn.from_euler_pyr(pitch, yaw, roll),
                start_f,
                end_f,
                fade,
                hold_mode,
            )
            self.dirty = True
            return (
                '{"ok":true,"cmd":"over_edit","bone":' + json_quote(self.rig.bones[b_idx].name)
                + ',"start":' + String(start_f)
                + ',"end":' + String(end_f)
                + ',"dirty":true}'
            )

        if cmd == "mirror":
            self.clip = mirror_clip_lr(self.rig, self.clip)
            self.dirty = True
            return '{"ok":true,"cmd":"mirror","clip":' + json_quote(self.clip.name) + ',"dirty":true}'

        if cmd == "hold_prop":
            var prop = doc.text(doc.object_get(root, "prop"), "sword")
            var frame = doc.integer(doc.object_get(root, "frame"), self.current_frame)
            var bone = doc.text(doc.object_get(root, "bone"), "rightHand")
            var offset = _json_vec3(doc, doc.object_get(root, "offset"), Vec3n())
            var euler = _json_vec3(doc, doc.object_get(root, "euler_deg"), Vec3n())
            self.clip.add_hold(PropHold(prop, frame, bone, offset, euler))
            self.dirty = True
            return (
                '{"ok":true,"cmd":"hold_prop","prop":' + json_quote(prop)
                + ',"bone":' + json_quote(bone)
                + ',"holds":' + String(len(self.clip.holds))
                + ',"dirty":true}'
            )

        if cmd == "openpose_fit":
            var view_deg = doc.number(doc.object_get(root, "view_deg"), 0.0)
            var kps = List[OpenPose2DPoint]()
            var kp_node = doc.object_get(root, "keypoints")
            if kp_node >= 0 and doc.array_size(kp_node) >= 14:
                var klen = doc.array_size(kp_node)
                for i in range(klen):
                    var item = doc.at(kp_node, i)
                    var x = doc.number(doc.at(item, 0), 0.5)
                    var y = doc.number(doc.at(item, 1), 0.5)
                    var cf = doc.number(doc.at(item, 2), 1.0)
                    kps.append(OpenPose2DPoint(x, y, cf))
            else:
                var sample_pose = evaluate_clip_pose(self.rig, self.clip, Float64(self.current_frame))
                kps = project_rig_to_openpose_18(self.rig, sample_pose.world_p, view_deg)
            var res = fit_openpose_18_to_rig(self.rig, kps, view_deg)
            var apply_frame = doc.integer(doc.object_get(root, "frame"), -1)
            if apply_frame >= 0:
                for b in range(self.rig.bone_count()):
                    self.clip.set_key(b, apply_frame, res.local_q[b], res.local_p[b], b == 0, "auto")
                self.dirty = True
            return (
                '{"ok":true,"cmd":"openpose_fit","reproj_error":' + _fmt_f64(res.reproj_error, 6)
                + ',"matched_joints":' + String(res.matched_joints)
                + "}"
            )

        if cmd == "foot_slide_audit":
            var rep = audit_foot_slide(self.rig, self.clip)
            return (
                '{"ok":true,"cmd":"foot_slide_audit","clip":' + json_quote(rep.clip_name)
                + ',"max_slide_mm":' + _fmt_f64(rep.max_slide_mm, 6)
                + ',"mean_slide_mm":' + _fmt_f64(rep.mean_slide_mm, 6)
                + ',"quat_flips_fixed":' + String(rep.quat_flips_fixed)
                + ',"pin_frames_checked":' + String(rep.pin_frames_checked)
                + ',"passed":' + ("true" if rep.passed else "false")
                + "}"
            )

        if cmd == "export_glb":
            var path = doc.text(doc.object_get(root, "path"), "")
            var overwrite = doc.boolean(doc.object_get(root, "overwrite"), False)
            if path.byte_length() > 0 and file_size(path) >= 0 and not overwrite:
                return '{"ok":false,"error":"file_exists","message":"Output file already exists; pass overwrite=true to replace"}'
            var glb = export_baked_clip_glb(self.rig, self.clip)
            var magic_ok = len(glb) >= 12 and _read_u32_le(glb, 0) == GLB_MAGIC and _read_u32_le(glb, 4) == GLB_VERSION
            var written = False
            if path.byte_length() > 0:
                var pdir = parent_directory(path)
                if pdir.byte_length() > 0:
                    _ = make_dirs(pdir)
                written = write_bytes(path, glb)
                if not written:
                    return '{"ok":false,"error":"write_failed","path":' + json_quote(path) + "}"
            return (
                '{"ok":true,"cmd":"export_glb","byte_length":' + String(len(glb))
                + ',"magic_ok":' + ("true" if magic_ok else "false")
                + ',"written":' + ("true" if written else "false")
                + ',"path":' + json_quote(path)
                + "}"
            )

        return '{"ok":false,"error":"unknown_command","cmd":' + json_quote(cmd) + "}"


def run_neko_anim_demo(out_dir: String = "") -> String:
    """Runs end-to-end verification across all 7 Neko-Animator subsystems and returns compact JSON."""
    var rig = make_ninja_rig()
    var eco_ok = (
        detect_human_slot("mixamorig:LeftUpLeg") == "left:upperLeg"
        and detect_human_slot("DEF-forearm.R") == "right:lowerArm"
        and detect_human_slot("thigh_l") == "left:upperLeg"
        and detect_human_slot("J_Bip_C_Hips") == "hips"
        and detect_human_slot("Bip01 L Thigh") == "left:upperLeg"
        and detect_human_slot("rightHand") == "right:hand"
    )
    var rest_ok = validate_rest_stands(rig, get_rest_world_positions(rig))
    var inv_binds = compute_inverse_bind_transforms(rig)
    var recovered_ok = validate_rest_stands(rig, extract_bind_rest_from_inverses(rig, inv_binds))

    var squat = build_ninja_preset_clip(rig, "SquatPinTest")
    var squat_audit = audit_foot_slide(rig, squat)

    var slash = build_ninja_preset_clip(rig, "Slash")
    var slash_f0 = evaluate_clip_pose(rig, slash, 0.0)
    var slash_f4 = evaluate_clip_pose(rig, slash, 4.0)
    var slash_f20 = evaluate_clip_pose(rig, slash, 20.0)
    var handoff_ok = (
        len(slash_f0.props) == 1
        and slash_f0.props[0].bone == "spine"
        and slash_f4.props[0].bone == "rightHand"
        and slash_f20.props[0].bone == "leftHand"
    )

    # Tween overshoot + over/fade edit + mirror
    var work = build_ninja_preset_clip(rig, "Greeting")
    tween_pose(work, 10, 1.25)
    apply_over_range_edit(work, rig.find_bone_by_slot("chest"), Quatn.from_euler_pyr(0.0, 15.0, 0.0), 4, 24, 4, False)
    var mirrored = mirror_clip_lr(rig, work)
    var tools_ok = len(mirrored.tracks) == rig.bone_count()

    # OpenPose 18-pt fit
    var test_pose = evaluate_clip_pose(rig, slash, 14.0)
    var kps = project_rig_to_openpose_18(rig, test_pose.world_p, 0.0)
    var op_res = fit_openpose_18_to_rig(rig, kps, 0.0)
    var op_ok = op_res.reproj_error < 0.02

    # Binary GLB bake & magic check
    var glb = export_baked_clip_glb(rig, squat)
    var glb_ok = (
        len(glb) >= 28
        and _read_u32_le(glb, 0) == GLB_MAGIC
        and _read_u32_le(glb, 4) == GLB_VERSION
        and Int(_read_u32_le(glb, 8)) == len(glb)
    )
    if out_dir.byte_length() > 0:
        _ = make_dirs(out_dir)
        _ = write_bytes(out_dir + "/squat_pin_test.glb", glb)

    var all_ok = eco_ok and rest_ok and recovered_ok and squat_audit.passed and handoff_ok and tools_ok and op_ok and glb_ok
    return (
        '{"all_ok":' + ("true" if all_ok else "false")
        + ',"bones":' + String(rig.bone_count())
        + ',"ecosystems_ok":' + ("true" if eco_ok else "false")
        + ',"rest_ok":' + ("true" if (rest_ok and recovered_ok) else "false")
        + ',"squat_max_slide_mm":' + _fmt_f64(squat_audit.max_slide_mm, 6)
        + ',"slash_handoff_ok":' + ("true" if handoff_ok else "false")
        + ',"openpose_reproj_err":' + _fmt_f64(op_res.reproj_error, 6)
        + ',"glb_bytes":' + String(len(glb))
        + "}"
    )


def run_neko_anim_presets_suite() -> String:
    """Bakes & audits all 7 Ninja moves + SquatPinTest for 0 NaNs, quat continuity, <0.1 mm slide, and valid GLB."""
    var rig = make_ninja_rig()
    var names = List[String]()
    names.append("Idle")
    names.append("Walk")
    names.append("Run")
    names.append("Slash")
    names.append("Backflip")
    names.append("Count")
    names.append("Greeting")
    names.append("SquatPinTest")

    var all_ok = True
    var worst_slide_mm = 0.0
    var total_glb_bytes = 0
    var total_flips_fixed = 0
    var total_nans = 0

    for i in range(len(names)):
        var clip = build_ninja_preset_clip(rig, names[i])
        var rep = audit_foot_slide(rig, clip)
        var glb = export_baked_clip_glb(rig, clip)
        var glb_ok = len(glb) >= 28 and _read_u32_le(glb, 0) == GLB_MAGIC and Int(_read_u32_le(glb, 8)) == len(glb)
        if rep.max_slide_mm > worst_slide_mm:
            worst_slide_mm = rep.max_slide_mm
        total_glb_bytes += len(glb)
        total_flips_fixed += rep.quat_flips_fixed
        total_nans += rep.nan_count
        if not (rep.passed and glb_ok):
            all_ok = False

    return (
        '{"all_ok":' + ("true" if all_ok else "false")
        + ',"preset_count":' + String(len(names))
        + ',"worst_slide_mm":' + _fmt_f64(worst_slide_mm, 6)
        + ',"total_nans":' + String(total_nans)
        + ',"quat_flips_fixed":' + String(total_flips_fixed)
        + ',"total_glb_bytes":' + String(total_glb_bytes)
        + "}"
    )


def run_neko_anim_agent_demo() -> String:
    """Exercises character-POV MCP verbs (`turn`, `pin`, `tween`, `foot_slide_audit`, `export_glb`)
    including `dirty`/`discard` and `overwrite` safety refusals.
    """
    var s = NekoAnimAgentSession()
    var r_stat = s.call("status", "{}")
    var r_turn = s.call("turn", '{"bone":"chest","frame":10,"pitch":15.0,"yaw":20.0,"roll":0.0}')
    var r_pin = s.call("pin", '{"limb":"leftFoot","start":0,"end":30,"lock_rot":true}')
    var r_tween = s.call("tween", '{"frame":5,"ratio":0.5}')
    var r_refuse_dirty = s.call("preset", '{"name":"SquatPinTest"}')
    var r_allow_dirty = s.call("preset", '{"name":"SquatPinTest","discard":true}')
    var r_audit = s.call("foot_slide_audit", "{}")

    var tmp_path = "/tmp/flint_neko_anim_agent_demo.glb"
    _ = remove_file(tmp_path)
    var r_exp1 = s.call("export_glb", '{"path":"' + tmp_path + '"}')
    var r_refuse_ow = s.call("export_glb", '{"path":"' + tmp_path + '"}')
    var r_allow_ow = s.call("export_glb", '{"path":"' + tmp_path + '","overwrite":true}')
    _ = remove_file(tmp_path)

    var all_ok = (
        _str_contains(r_stat, '"ok":true')
        and _str_contains(r_turn, '"ok":true')
        and _str_contains(r_pin, '"ok":true')
        and _str_contains(r_tween, '"ok":true')
        and _str_contains(r_refuse_dirty, '"error":"dirty_unsaved"')
        and _str_contains(r_allow_dirty, '"ok":true')
        and _str_contains(r_audit, '"passed":true')
        and _str_contains(r_exp1, '"written":true')
        and _str_contains(r_refuse_ow, '"error":"file_exists"')
        and _str_contains(r_allow_ow, '"written":true')
    )
    return (
        '{"all_ok":' + ("true" if all_ok else "false")
        + ',"calls":' + String(s.call_count)
        + ',"dirty_guard_ok":' + ("true" if _str_contains(r_refuse_dirty, '"error":"dirty_unsaved"') else "false")
        + ',"overwrite_guard_ok":' + ("true" if _str_contains(r_refuse_ow, '"error":"file_exists"') else "false")
        + "}"
    )
