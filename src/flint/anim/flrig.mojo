"""Binary `.flrig` v2 (`FRIG` FourCC) Rig, Inverse-Bind, DOF Cone Limit, IK Chain, Constraint, Ragdoll & Socket Codec (`flint.anim.flrig`)."""
from flint.anim.jacobian_ik import FullBodyIkChain, FullBodyIkSolver, JointConeLimit
from flint.anim.pose import invert_affine_mat4
from flint.anim.procedural import FootPlantSolver
from flint.assets.model import NativeModel
from flint.core.math import Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.core.transform import Mat4, Quat, trs
from flint.platform.os import read_bytes, write_bytes

comptime FRIG_FOURCC: UInt32 = fourcc("FRIG")
comptime FRIG_IK_ROLES_FOURCC: UInt32 = fourcc("IKRL")
comptime FRIG_HINGE_JOINTS_FOURCC: UInt32 = fourcc("HJNT")
comptime FRIG_VERSION: Int = 2

comptime FRIG_IK_TWO_BONE: Int = 0
comptime FRIG_IK_FABRIK: Int = 1
comptime FRIG_IK_SDLS: Int = 2
comptime FRIG_IK_FULL_BODY: Int = 3

comptime FRIG_IK_ROLE_AUTO: Int = 0
comptime FRIG_IK_ROLE_LEG: Int = 1
comptime FRIG_IK_ROLE_ARM: Int = 2
comptime FRIG_IK_ROLE_SPINE: Int = 3
comptime FRIG_IK_ROLE_TAIL: Int = 4


struct FrigJointDef(Copyable, Movable):
    var name: String
    var parent_index: Int
    var translation: Vec3
    var rotation: Quat
    var scale: Vec3
    # .flrig v2: inverse-bind matrix & per-joint DOF swing-twist cone limits
    var inverse_bind: Mat4
    var has_inverse_bind: Bool
    var has_dof_limits: Bool
    var twist_axis: Vec3
    var swing_x_rad: Float32
    var swing_z_rad: Float32
    var twist_min_rad: Float32
    var twist_max_rad: Float32
    # .flrig v2 optional `HJNT` sub-blob: per-joint 1-DOF/anatomical hinge limits
    var is_hinge: Bool
    var hinge_axis: Vec3
    var hinge_min_rad: Float32
    var hinge_max_rad: Float32
    var hinge_off_axis_rad: Float32
    var hinge_allow_twist: Bool

    def __init__(
        out self,
        name: String = "",
        parent_index: Int = -1,
        translation: Vec3 = Vec3(),
        rotation: Quat = Quat.identity(),
        scale: Vec3 = Vec3(1.0, 1.0, 1.0),
    ):
        self.name = name
        self.parent_index = parent_index
        self.translation = translation
        self.rotation = rotation
        self.scale = scale
        self.inverse_bind = Mat4()
        self.has_inverse_bind = False
        self.has_dof_limits = False
        self.twist_axis = Vec3(0.0, 1.0, 0.0)
        self.swing_x_rad = Float32(1.134464)
        self.swing_z_rad = Float32(1.134464)
        self.twist_min_rad = Float32(-0.785398)
        self.twist_max_rad = Float32(0.785398)
        self.is_hinge = False
        self.hinge_axis = Vec3(1.0, 0.0, 0.0)
        self.hinge_min_rad = Float32(-2.6)
        self.hinge_max_rad = Float32(2.6)
        self.hinge_off_axis_rad = Float32(0.0)
        self.hinge_allow_twist = False

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.parent_index = copy.parent_index
        self.translation = copy.translation
        self.rotation = copy.rotation
        self.scale = copy.scale
        self.inverse_bind = copy.inverse_bind.copy()
        self.has_inverse_bind = copy.has_inverse_bind
        self.has_dof_limits = copy.has_dof_limits
        self.twist_axis = copy.twist_axis
        self.swing_x_rad = copy.swing_x_rad
        self.swing_z_rad = copy.swing_z_rad
        self.twist_min_rad = copy.twist_min_rad
        self.twist_max_rad = copy.twist_max_rad
        self.is_hinge = copy.is_hinge
        self.hinge_axis = copy.hinge_axis
        self.hinge_min_rad = copy.hinge_min_rad
        self.hinge_max_rad = copy.hinge_max_rad
        self.hinge_off_axis_rad = copy.hinge_off_axis_rad
        self.hinge_allow_twist = copy.hinge_allow_twist

    def set_dof_limits(
        mut self,
        swing_x_rad: Float32,
        swing_z_rad: Float32,
        twist_min_rad: Float32,
        twist_max_rad: Float32,
        twist_axis: Vec3 = Vec3(0.0, 1.0, 0.0),
    ):
        self.has_dof_limits = True
        self.swing_x_rad = swing_x_rad
        self.swing_z_rad = swing_z_rad
        self.twist_min_rad = twist_min_rad
        self.twist_max_rad = twist_max_rad
        self.twist_axis = twist_axis.normalized()

    def set_hinge_limits(
        mut self,
        hinge_axis: Vec3,
        hinge_min_rad: Float32,
        hinge_max_rad: Float32,
        hinge_off_axis_rad: Float32 = Float32(0.0),
        hinge_allow_twist: Bool = False,
        twist_axis: Vec3 = Vec3(0.0, 1.0, 0.0),
        twist_min_rad: Float32 = Float32(0.0),
        twist_max_rad: Float32 = Float32(0.0),
    ):
        """Marks this joint as a planar/anatomical hinge persisted in `.flrig` v2 `HJNT`."""
        self.has_dof_limits = True
        self.is_hinge = True
        var ax = hinge_axis.normalized()
        if ax.length_squared() < Float32(1.0e-8):
            ax = Vec3(1.0, 0.0, 0.0)
        self.hinge_axis = ax
        self.hinge_min_rad = min(hinge_min_rad, hinge_max_rad)
        self.hinge_max_rad = max(hinge_min_rad, hinge_max_rad)
        self.hinge_off_axis_rad = max(Float32(0.0), hinge_off_axis_rad)
        self.hinge_allow_twist = hinge_allow_twist
        if hinge_allow_twist or self.hinge_off_axis_rad > Float32(0.0):
            var ta = twist_axis.normalized()
            self.twist_axis = ta if ta.length_squared() > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
            self.twist_min_rad = min(twist_min_rad, twist_max_rad)
            self.twist_max_rad = max(twist_min_rad, twist_max_rad)
        else:
            self.twist_axis = ax
            self.twist_min_rad = self.hinge_min_rad
            self.twist_max_rad = self.hinge_max_rad


struct FrigIkChainDef(Copyable, Movable):
    """Serialized IK chain definition in `.flrig` v2 (`two_bone`, `fabrik`, `sdls`, `full_body`)
    with explicit semantic role (`AUTO`, `LEG`, `ARM`, `SPINE`, `TAIL`)."""
    var name: String
    var root_joint: String
    var mid_joint: String
    var end_joint: String
    var pole_local: Vec3
    var chain_kind: Int
    var role: Int

    def __init__(
        out self,
        name: String = "",
        root_joint: String = "",
        mid_joint: String = "",
        end_joint: String = "",
        pole_local: Vec3 = Vec3(0.0, 0.0, 1.0),
        chain_kind: Int = FRIG_IK_TWO_BONE,
        role: Int = FRIG_IK_ROLE_AUTO,
    ):
        self.name = name
        self.root_joint = root_joint
        self.mid_joint = mid_joint
        self.end_joint = end_joint
        self.pole_local = pole_local
        self.chain_kind = chain_kind
        self.role = role

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.root_joint = copy.root_joint
        self.mid_joint = copy.mid_joint
        self.end_joint = copy.end_joint
        self.pole_local = copy.pole_local
        self.chain_kind = copy.chain_kind
        self.role = copy.role


@fieldwise_init
struct FrigConstraintDef(Copyable, ImplicitlyCopyable, Movable):
    """Serialized closed-loop rig constraint payload in `.flrig` v2 (mirrors `RigConstraint`)."""
    var kind: Int
    var node_a: Int
    var node_b: Int
    var target_value: Float32
    var min_limit: Float32
    var max_limit: Float32
    var stiffness: Float32

    def __init__(out self):
        self.kind = 0
        self.node_a = -1
        self.node_b = -1
        self.target_value = Float32(1.0)
        self.min_limit = Float32(-3.14159)
        self.max_limit = Float32(3.14159)
        self.stiffness = Float32(1.0)


@fieldwise_init
struct RagdollBoneConfig(Copyable, Movable):
    var bone_name: String
    var radius: Float32
    var length: Float32
    var mass: Float32

    def __init__(out self):
        self.bone_name = String()
        self.radius = Float32(0.1)
        self.length = Float32(0.3)
        self.mass = Float32(1.0)


struct RagdollChain(Copyable, Movable):
    var name: String
    var bones: List[RagdollBoneConfig]

    def __init__(out self, name: String = ""):
        self.name = name
        self.bones = List[RagdollBoneConfig]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.bones = copy.bones.copy()


@fieldwise_init
struct FrigSocketDef(Copyable, Movable):
    var name: String
    var bone_name: String
    var translation: Vec3
    var rotation: Quat
    var scale: Vec3

    def __init__(out self):
        self.name = String()
        self.bone_name = String()
        self.translation = Vec3()
        self.rotation = Quat.identity()
        self.scale = Vec3(1.0, 1.0, 1.0)


struct FrigRigDef(Copyable, Movable):
    var name: String
    var joints: List[FrigJointDef]
    var ragdoll_chains: List[RagdollChain]
    var sockets: List[FrigSocketDef]
    var ik_chains: List[FrigIkChainDef]
    var constraints: List[FrigConstraintDef]
    var source_version: Int

    def __init__(out self, name: String = ""):
        self.name = name
        self.joints = List[FrigJointDef]()
        self.ragdoll_chains = List[RagdollChain]()
        self.sockets = List[FrigSocketDef]()
        self.ik_chains = List[FrigIkChainDef]()
        self.constraints = List[FrigConstraintDef]()
        self.source_version = 0

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.joints = copy.joints.copy()
        self.ragdoll_chains = copy.ragdoll_chains.copy()
        self.sockets = copy.sockets.copy()
        self.ik_chains = copy.ik_chains.copy()
        self.constraints = copy.constraints.copy()
        self.source_version = copy.source_version

    def has_hinge_joints(self) -> Bool:
        for i in range(len(self.joints)):
            if self.joints[i].is_hinge:
                return True
        return False

    def has_v2_extensions(self) -> Bool:
        if len(self.ik_chains) > 0 or len(self.constraints) > 0:
            return True
        for i in range(len(self.joints)):
            if self.joints[i].has_inverse_bind or self.joints[i].has_dof_limits or self.joints[i].is_hinge:
                return True
        return False

    def find_joint(self, name: String) -> Int:
        for i in range(len(self.joints)):
            if self.joints[i].name == name:
                return i
        return -1

    def compute_inverse_bind_matrices(mut self):
        """Computes exact rest-pose inverse-bind matrices `IBM[i] = inv(W_rest[i])` for all joints."""
        var nj = len(self.joints)
        if nj == 0:
            return
        var world = List[Mat4](length=nj, fill=Mat4())
        var done = List[Bool](length=nj, fill=False)
        for _ in range(nj):
            var progressed = False
            for i in range(nj):
                if done[i]:
                    continue
                var p = self.joints[i].parent_index
                if p < 0 or p >= nj:
                    world[i] = trs(self.joints[i].translation, self.joints[i].rotation, self.joints[i].scale)
                    done[i] = True
                    progressed = True
                elif done[p]:
                    var loc = trs(self.joints[i].translation, self.joints[i].rotation, self.joints[i].scale)
                    world[i] = world[p].multiply(loc)
                    done[i] = True
                    progressed = True
            if not progressed:
                break
        for i in range(nj):
            self.joints[i].inverse_bind = invert_affine_mat4(world[i])
            self.joints[i].has_inverse_bind = True


def validate_rig_bindings(rig: FrigRigDef) raises:
    """Validates joint parent indices and verifies all socket and ragdoll bone names resolve."""
    var nj = len(rig.joints)
    for i in range(nj):
        var p = rig.joints[i].parent_index
        if p < -1 or p >= nj or p == i:
            raise Error(
                "FrigRigDef '" + rig.name + "': invalid parent_index " + String(p)
                + " on joint '" + rig.joints[i].name + "'"
            )
    for si in range(len(rig.sockets)):
        ref s = rig.sockets[si]
        if rig.find_joint(s.bone_name) < 0:
            raise Error(
                "FrigRigDef '" + rig.name + "': unresolved socket bone '" + s.bone_name
                + "' in socket '" + s.name + "'"
            )
    for ci in range(len(rig.ragdoll_chains)):
        ref ch = rig.ragdoll_chains[ci]
        for bi in range(len(ch.bones)):
            ref b = ch.bones[bi]
            if rig.find_joint(b.bone_name) < 0:
                raise Error(
                    "FrigRigDef '" + rig.name + "': unresolved ragdoll bone '" + b.bone_name
                    + "' in chain '" + ch.name + "'"
                )


def save_flrig_bytes(rig: FrigRigDef) -> List[UInt8]:
    var emit_v1 = (rig.source_version == 1) and (not rig.has_v2_extensions())
    var out_ver = 1 if emit_v1 else FRIG_VERSION
    var w = BlobWriter()
    w.begin(FRIG_FOURCC, out_ver)
    w.text(rig.name)

    w.u32(UInt32(len(rig.joints)))
    for i in range(len(rig.joints)):
        ref j = rig.joints[i]
        w.text(j.name)
        w.integer(j.parent_index)
        w.vec3(j.translation)
        w.quat(j.rotation)
        w.vec3(j.scale)

    w.u32(UInt32(len(rig.ragdoll_chains)))
    for ci in range(len(rig.ragdoll_chains)):
        ref ch = rig.ragdoll_chains[ci]
        w.text(ch.name)
        w.u32(UInt32(len(ch.bones)))
        for bi in range(len(ch.bones)):
            ref b = ch.bones[bi]
            w.text(b.bone_name)
            w.f32(b.radius)
            w.f32(b.length)
            w.f32(b.mass)

    w.u32(UInt32(len(rig.sockets)))
    for si in range(len(rig.sockets)):
        ref s = rig.sockets[si]
        w.text(s.name)
        w.text(s.bone_name)
        w.vec3(s.translation)
        w.quat(s.rotation)
        w.vec3(s.scale)

    # .flrig v2 payload: per-joint inverse-bind matrices + DOF swing-twist cone limits,
    # IK chains, and serialized RigConstraint definitions.
    if not emit_v1:
        for i in range(len(rig.joints)):
            ref j = rig.joints[i]
            w.boolean(j.has_inverse_bind)
            for m in range(16):
                w.f32(j.inverse_bind.values[m])
            w.boolean(j.has_dof_limits)
            w.vec3(j.twist_axis)
            w.f32(j.swing_x_rad)
            w.f32(j.swing_z_rad)
            w.f32(j.twist_min_rad)
            w.f32(j.twist_max_rad)

        w.u32(UInt32(len(rig.ik_chains)))
        for ci in range(len(rig.ik_chains)):
            ref ik = rig.ik_chains[ci]
            w.text(ik.name)
            w.text(ik.root_joint)
            w.text(ik.mid_joint)
            w.text(ik.end_joint)
            w.vec3(ik.pole_local)
            w.integer(ik.chain_kind)

        w.u32(UInt32(len(rig.constraints)))
        for ci in range(len(rig.constraints)):
            ref c = rig.constraints[ci]
            w.integer(c.kind)
            w.integer(c.node_a)
            w.integer(c.node_b)
            w.f32(c.target_value)
            w.f32(c.min_limit)
            w.f32(c.max_limit)
            w.f32(c.stiffness)

        # Backward-compatible optional `.flrig` v2 IK chain role sub-blob (`IKRL`)
        if len(rig.ik_chains) > 0:
            w.begin(FRIG_IK_ROLES_FOURCC, 1)
            w.u32(UInt32(len(rig.ik_chains)))
            for ci in range(len(rig.ik_chains)):
                w.integer(rig.ik_chains[ci].role)
            w.end()

        # Backward-compatible optional `.flrig` v2 per-joint hinge sub-blob (`HJNT`)
        if rig.has_hinge_joints():
            w.begin(FRIG_HINGE_JOINTS_FOURCC, 1)
            w.u32(UInt32(len(rig.joints)))
            for ji in range(len(rig.joints)):
                ref j = rig.joints[ji]
                w.boolean(j.is_hinge)
                w.vec3(j.hinge_axis)
                w.f32(j.hinge_min_rad)
                w.f32(j.hinge_max_rad)
                w.f32(j.hinge_off_axis_rad)
                w.boolean(j.hinge_allow_twist)
            w.end()

    w.end()
    return w.data.copy()


def save_flrig_file(path: String, rig: FrigRigDef) -> Bool:
    var bytes = save_flrig_bytes(rig)
    return write_bytes(path, bytes)


def load_flrig_bytes(data: List[UInt8]) raises -> FrigRigDef:
    if len(data) < 12:
        raise Error("invalid or empty .flrig buffer")
    var r = BlobReader(data.copy())
    var version = r.enter(FRIG_FOURCC, FRIG_VERSION)
    var out = FrigRigDef(r.text())
    out.source_version = version
    if r.failed:
        raise Error("corrupted .flrig header")

    var nj = Int(r.u32())
    if r.failed or nj < 0 or nj > 65536 or nj > max(0, r.limit() - r.offset) // 40:
        raise Error("corrupted .flrig joint count")
    for _ in range(nj):
        var jn = r.text()
        var pi = r.integer()
        var tr = r.vec3()
        var rt = r.quat()
        var sc = r.vec3()
        if r.failed:
            raise Error("truncated .flrig joint entry")
        out.joints.append(FrigJointDef(jn, pi, tr, rt, sc))

    var nc = Int(r.u32())
    if r.failed or nc < 0 or nc > 4096 or nc > max(0, r.limit() - r.offset) // 8:
        raise Error("corrupted .flrig ragdoll chain count")
    for _ in range(nc):
        var ch = RagdollChain(r.text())
        var nb = Int(r.u32())
        if r.failed or nb < 0 or nb > 4096 or nb > max(0, r.limit() - r.offset) // 16:
            raise Error("corrupted .flrig ragdoll bone count")
        for _ in range(nb):
            var bn = r.text()
            var rad = r.f32()
            var ln = r.f32()
            var ms = r.f32()
            if r.failed:
                raise Error("truncated .flrig ragdoll bone entry")
            ch.bones.append(RagdollBoneConfig(bn, rad, ln, ms))
        out.ragdoll_chains.append(ch^)

    var ns = Int(r.u32())
    if r.failed or ns < 0 or ns > 65536 or ns > max(0, r.limit() - r.offset) // 48:
        raise Error("corrupted .flrig socket count")
    for _ in range(ns):
        var sn = r.text()
        var bn = r.text()
        var tr = r.vec3()
        var rt = r.quat()
        var sc = r.vec3()
        if r.failed:
            raise Error("truncated .flrig socket entry")
        out.sockets.append(FrigSocketDef(sn, bn, tr, rt, sc))

    if version >= 2:
        for i in range(nj):
            out.joints[i].has_inverse_bind = r.boolean()
            for m in range(16):
                out.joints[i].inverse_bind.values[m] = r.f32()
            out.joints[i].has_dof_limits = r.boolean()
            out.joints[i].twist_axis = r.vec3()
            out.joints[i].swing_x_rad = r.f32()
            out.joints[i].swing_z_rad = r.f32()
            out.joints[i].twist_min_rad = r.f32()
            out.joints[i].twist_max_rad = r.f32()
            if r.failed:
                raise Error("truncated .flrig v2 joint IBM/DOF entry")

        var n_ik = Int(r.u32())
        if r.failed or n_ik < 0 or n_ik > 4096:
            raise Error("corrupted .flrig v2 ik_chain count")
        for _ in range(n_ik):
            var ik_name = r.text()
            var rj = r.text()
            var mj = r.text()
            var ej = r.text()
            var pl = r.vec3()
            var ck = r.integer()
            if r.failed:
                raise Error("truncated .flrig v2 ik_chain entry")
            out.ik_chains.append(FrigIkChainDef(ik_name, rj, mj, ej, pl, ck))

        var n_con = Int(r.u32())
        if r.failed or n_con < 0 or n_con > 16384:
            raise Error("corrupted .flrig v2 constraint count")
        for _ in range(n_con):
            var k = r.integer()
            var a = r.integer()
            var b = r.integer()
            var tv = r.f32()
            var mn = r.f32()
            var mx = r.f32()
            var st = r.f32()
            if r.failed:
                raise Error("truncated .flrig v2 constraint entry")
            out.constraints.append(FrigConstraintDef(k, a, b, tv, mn, mx, st))

        # Optional backward-compatible `.flrig` v2 sub-blobs (`IKRL`, `HJNT`)
        while r.offset + 12 <= r.limit():
            var sub_tag = r.peek_tag()
            if sub_tag == FRIG_IK_ROLES_FOURCC:
                _ = r.enter(FRIG_IK_ROLES_FOURCC, 1)
                var n_roles = Int(r.u32())
                if r.failed or n_roles < 0 or n_roles > 4096:
                    raise Error("corrupted .flrig v2 ik_role count")
                for ci in range(n_roles):
                    var rv = r.integer()
                    if r.failed:
                        raise Error("truncated .flrig v2 ik_role entry")
                    if ci < len(out.ik_chains):
                        out.ik_chains[ci].role = rv
                r.leave()
            elif sub_tag == FRIG_HINGE_JOINTS_FOURCC:
                _ = r.enter(FRIG_HINGE_JOINTS_FOURCC, 1)
                var n_hj = Int(r.u32())
                if r.failed or n_hj < 0 or n_hj > 65536:
                    raise Error("corrupted .flrig v2 hinge joint count")
                for ji in range(n_hj):
                    var is_h = r.boolean()
                    var h_ax = r.vec3()
                    var h_min = r.f32()
                    var h_max = r.f32()
                    var h_off = r.f32()
                    var h_tw = r.boolean()
                    if r.failed:
                        raise Error("truncated .flrig v2 hinge joint entry")
                    if ji < len(out.joints):
                        out.joints[ji].is_hinge = is_h
                        out.joints[ji].hinge_axis = (
                            h_ax.normalized()
                            if h_ax.length_squared() > Float32(1.0e-8)
                            else Vec3(1.0, 0.0, 0.0)
                        )
                        out.joints[ji].hinge_min_rad = h_min
                        out.joints[ji].hinge_max_rad = h_max
                        out.joints[ji].hinge_off_axis_rad = max(Float32(0.0), h_off)
                        out.joints[ji].hinge_allow_twist = h_tw
                r.leave()
            else:
                break

    r.leave()
    if r.failed:
        raise Error("corrupted .flrig payload tail")
    return out^


def load_flrig_file(path: String) raises -> FrigRigDef:
    var raw = read_bytes(path)
    if len(raw) == 0:
        raise Error("failed to read .flrig file: " + path)
    return load_flrig_bytes(raw)


def apply_flrig_v2_to_model_and_ik(
    rig: FrigRigDef,
    mut model: NativeModel,
    mut fbik: FullBodyIkSolver,
    mut foot_plant: FootPlantSolver,
) -> Tuple[Int, Int, Int]:
    """Consumes `.flrig` v2 extensions into live runtime structures:
    1. Applies authored inverse-bind matrices onto matching `NativeModel.skins` joints.
    2. Registers per-joint swing-twist DOF cone limits onto `FullBodyIkSolver`.
    3. Wires ONLY explicit `FRIG_IK_ROLE_LEG` two-bone chains onto `FootPlantSolver`,
       while routing arm/spine/tail and `FRIG_IK_FABRIK`/`FRIG_IK_SDLS`/`FRIG_IK_FULL_BODY`
       chains onto `FullBodyIkSolver`.
    Returns `(ibms_applied, dof_limits_applied, ik_chains_applied)`."""
    var ibms_applied = 0
    var dofs_applied = 0
    var iks_applied = 0
    for ji in range(len(rig.joints)):
        ref j = rig.joints[ji]
        var node_idx = model.find_node(j.name)
        if node_idx < 0:
            continue
        if j.has_inverse_bind:
            for si in range(len(model.skins)):
                ref sk = model.skins[si]
                for k in range(len(sk.joints)):
                    if sk.joints[k] == node_idx and (k + 1) * 16 <= len(sk.inverse_bind):
                        for m in range(16):
                            sk.inverse_bind[k * 16 + m] = j.inverse_bind.values[m]
                        ibms_applied += 1
        if j.has_dof_limits or j.is_hinge:
            var h_ax = j.hinge_axis.normalized()
            if h_ax.length_squared() < Float32(1.0e-8):
                h_ax = Vec3(1.0, 0.0, 0.0)
            var t_ax = j.twist_axis.normalized()
            if t_ax.length_squared() < Float32(1.0e-8):
                t_ax = h_ax if j.is_hinge else Vec3(0.0, 1.0, 0.0)
            var lim = JointConeLimit(
                bone_node=node_idx,
                twist_axis=t_ax,
                swing_x_rad=j.swing_x_rad,
                swing_z_rad=j.swing_z_rad,
                twist_min_rad=j.twist_min_rad,
                twist_max_rad=j.twist_max_rad,
                stiffness=Float32(0.15),
                rest_rot=j.rotation.normalized(),
                mass_weight=Float32(1.0),
                is_hinge=j.is_hinge,
                hinge_axis=h_ax,
                hinge_min_rad=j.hinge_min_rad,
                hinge_max_rad=j.hinge_max_rad,
                hinge_off_axis_rad=j.hinge_off_axis_rad,
                hinge_allow_twist=j.hinge_allow_twist,
            )
            fbik.add_joint_limit(lim)
            dofs_applied += 1
    for ci in range(len(rig.ik_chains)):
        ref ch = rig.ik_chains[ci]
        var r_idx = model.find_node(ch.root_joint)
        var m_idx = model.find_node(ch.mid_joint)
        var e_idx = model.find_node(ch.end_joint)
        if ch.chain_kind == FRIG_IK_TWO_BONE and ch.role == FRIG_IK_ROLE_LEG:
            if r_idx >= 0 and m_idx >= 0 and e_idx >= 0:
                foot_plant.add_leg(r_idx, m_idx, e_idx, Float32(0.10), ch.pole_local)
                iks_applied += 1
        elif (
            ch.chain_kind == FRIG_IK_TWO_BONE
            or ch.chain_kind == FRIG_IK_FABRIK
            or ch.chain_kind == FRIG_IK_SDLS
            or ch.chain_kind == FRIG_IK_FULL_BODY
        ):
            if r_idx >= 0 and e_idx >= 0:
                fbik.add_chain(
                    FullBodyIkChain(ch.name, r_idx, m_idx, e_idx, ch.pole_local, ch.chain_kind, ch.role)
                )
                if ch.chain_kind == FRIG_IK_FULL_BODY and fbik.pelvis_node < 0:
                    fbik.pelvis_node = r_idx
                iks_applied += 1
    for ci in range(len(rig.constraints)):
        ref c = rig.constraints[ci]
        if c.kind == 2 and c.node_a >= 0:
            var j_idx = c.node_a
            var node_idx = j_idx
            if j_idx < len(rig.joints):
                var found = model.find_node(rig.joints[j_idx].name)
                if found >= 0:
                    node_idx = found
            var hlim = JointConeLimit(
                bone_node=node_idx,
                twist_axis=Vec3(0.0, 1.0, 0.0),
                swing_x_rad=Float32(1.57),
                swing_z_rad=Float32(1.57),
                twist_min_rad=c.min_limit,
                twist_max_rad=c.max_limit,
                stiffness=max(Float32(0.05), min(Float32(1.0), c.stiffness)),
                rest_rot=Quat.identity(),
                mass_weight=Float32(1.0),
                is_hinge=True,
                hinge_axis=Vec3(1.0, 0.0, 0.0),
                hinge_min_rad=c.min_limit,
                hinge_max_rad=c.max_limit,
            )
            fbik.add_joint_limit(hlim)
            dofs_applied += 1
    return (ibms_applied, dofs_applied, iks_applied)


def resolve_flrig_socket_node(rig: FrigRigDef, sock: FrigSocketDef, model: NativeModel) -> Int:
    """Resolves a `FrigSocketDef.bone_name` against `model` nodes or `rig.joints`."""
    if sock.bone_name.byte_length() == 0:
        return -1
    var n_idx = model.find_node(sock.bone_name)
    if n_idx >= 0:
        return n_idx
    for ji in range(len(rig.joints)):
        if rig.joints[ji].name == sock.bone_name:
            return ji
    return -1
