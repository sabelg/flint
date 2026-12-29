"""Declarative Rig-Pipe DSL & Zero-GPU 8-Frame Contact-Sheet PNG Renderer (`flint.anim.rig_pipe`).

100% Pure Mojo 1.2 adaptation of `BoneDry-Pipe` & zero-GPU contact-sheet verification from
*wrong-nebula/bonedry* (MIT License):
  - `rig_pipe_spec()`: concise operator grammar reference for AI agents & developers.
  - `eval_rig_pipe(script)`: executes compact `|`-separated rigging, IK, quadruped gait,
    inertialization, mechanical XPBD coupler, and Blow & Binstock inertia pipelines.
  - `render_rig_contact_sheet_png(script, width, height)`: zero-GPU 4x2 (8-frame) orthographic
    skeleton + joint + target crosshair software renderer encoded directly via `encode_png`.
"""
from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt

from flint.anim.flrig import (
    FRIG_IK_FULL_BODY,
    FRIG_IK_ROLE_ARM,
    FRIG_IK_ROLE_LEG,
    FRIG_IK_ROLE_SPINE,
    FRIG_IK_ROLE_TAIL,
    FRIG_IK_TWO_BONE,
    FrigConstraintDef,
    FrigIkChainDef,
    FrigJointDef,
    FrigRigDef,
    save_flrig_bytes,
    save_flrig_file,
)
from flint.anim.retarget import (
    R_CHEST,
    R_HEAD,
    R_HIPS,
    R_L_FOOT,
    R_L_HAND,
    R_L_LOWER_ARM,
    R_L_LOWER_LEG,
    R_L_UPPER_ARM,
    R_L_UPPER_LEG,
    R_NECK,
    R_R_FOOT,
    R_R_HAND,
    R_R_LOWER_ARM,
    R_R_LOWER_LEG,
    R_R_UPPER_ARM,
    R_R_UPPER_LEG,
    R_SPINE,
    RetargetSkeleton,
    detect_humanoid_roles,
)
from flint.anim.geodesic_rig import (
    CONSTRAINT_DISTANCE,
    CONSTRAINT_GEAR_RATIO,
    CONSTRAINT_HINGE_LIMIT,
    RigBoneSegment,
    RigConstraint,
    bind_mesh_geodesic_voxel_parallel,
    extract_medial_skeleton_from_mesh,
    fit_skeleton_to_mesh_interior,
    solve_rig_constraints,
)
from flint.anim.inertialize import InertializeScalar
from flint.anim.jacobian_ik import IkChain, IkJoint, solve_ik_fabrik, solve_ik_sdls, solve_two_bone_positions
from flint.anim.skinning import compute_cor, compute_cor_n
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.image import encode_png
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeSkin, bake_mesh_instance
from flint.core.detmath import det_atan2
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Quat, Vec3
from flint.core.transform import Mat4
from flint.ml.make_it_animatable import MakeItAnimatable, rig_native_model
from flint.ml.unirig import UrGenConfig, UrSkeleton
from flint.ml.unirig_rig import UniRig, rig_native_model as unirig_rig_native_model, top_influences
from flint.ml.unirig_skin import voxel_skin
from flint.platform.os import file_size, read_bytes, write_file_durable
from flint.physics.poly_inertia import compute_brep_inertia
from flint.physics.rca_ccd import (
    xpbd_gear_couple,
    xpbd_piston_actuator,
    xpbd_spatial_tendon,
)
from flint.procedural.brep import brep_box, brep_cylinder
from flint.procedural.brush_level import BrushLevel

comptime _TAU: Float32 = 6.28318530


struct RigPipeResult(Copyable, Movable):
    var ok: Bool
    var ops_executed: Int
    var joints: List[Vec3]
    var edges_a: List[Int]
    var edges_b: List[Int]
    var has_target: Bool
    var target: Vec3
    var residual: Float32
    var mass_kg: Float64
    var principal_inertia: Vec3
    var scalar_out: Float32
    var summary: String
    var errors: List[String]
    var has_flrig: Bool
    var rig: FrigRigDef
    var flrig_bytes: List[UInt8]
    var has_bound_mesh: Bool
    var bound_mesh: NativeMesh
    var bound_vertices: Int
    var cor_computed: Bool
    var constraints_solved: Int
    var voxel_res_used: Int
    var sparse_voxel_mode: Bool
    var used_parallel_dijkstra: Bool
    var reused_external_pool: Bool
    var interior_fitted_joints: Int
    var autorig_mode: String

    def __init__(out self):
        self.ok = True
        self.ops_executed = 0
        self.joints = List[Vec3]()
        self.edges_a = List[Int]()
        self.edges_b = List[Int]()
        self.has_target = False
        self.target = Vec3()
        self.residual = Float32(0.0)
        self.mass_kg = 0.0
        self.principal_inertia = Vec3()
        self.scalar_out = Float32(0.0)
        self.summary = ""
        self.errors = List[String]()
        self.has_flrig = False
        self.rig = FrigRigDef()
        self.flrig_bytes = List[UInt8]()
        self.has_bound_mesh = False
        self.bound_mesh = NativeMesh()
        self.bound_vertices = 0
        self.cor_computed = False
        self.constraints_solved = 0
        self.voxel_res_used = 0
        self.sparse_voxel_mode = False
        self.used_parallel_dijkstra = False
        self.reused_external_pool = False
        self.interior_fitted_joints = 0
        self.autorig_mode = ""

    def __init__(out self, *, copy: Self):
        self.ok = copy.ok
        self.ops_executed = copy.ops_executed
        self.joints = copy.joints.copy()
        self.edges_a = copy.edges_a.copy()
        self.edges_b = copy.edges_b.copy()
        self.has_target = copy.has_target
        self.target = copy.target
        self.residual = copy.residual
        self.mass_kg = copy.mass_kg
        self.principal_inertia = copy.principal_inertia
        self.scalar_out = copy.scalar_out
        self.summary = copy.summary
        self.errors = copy.errors.copy()
        self.has_flrig = copy.has_flrig
        self.rig = copy.rig.copy()
        self.flrig_bytes = copy.flrig_bytes.copy()
        self.has_bound_mesh = copy.has_bound_mesh
        self.bound_mesh = copy.bound_mesh.copy()
        self.bound_vertices = copy.bound_vertices
        self.cor_computed = copy.cor_computed
        self.constraints_solved = copy.constraints_solved
        self.voxel_res_used = copy.voxel_res_used
        self.sparse_voxel_mode = copy.sparse_voxel_mode
        self.used_parallel_dijkstra = copy.used_parallel_dijkstra
        self.reused_external_pool = copy.reused_external_pool
        self.interior_fitted_joints = copy.interior_fitted_joints
        self.autorig_mode = copy.autorig_mode


def rig_pipe_spec() -> String:
    """Compact operator specification for AI agents and CLI users."""
    return (
        "Flint Rig-Pipe DSL (operators separated by '|'):\n"
        "  chain <n> <len>                  Build N-DOF serial arm (alternating Z/Y revolute joints)\n"
        "  template <humanoid|quadruped|arm> Build template skeleton with DOF limits & IK chains\n"
        "  mesh_biped                       Generate procedural biped mesh for geodesic auto-binding\n"
        "  load_glb <path>                  Load primary NativeMesh from a binary .glb asset\n"
        "  autorig <unirig|mia|geodesic|medial|humanoid|quadruped|arm> [dir|res] [res]\n"
        "                                   Auto-rig active mesh via UniRig ONNX (unirig <dir>),\n"
        "                                   Make-It-Animatable ONNX (mia <dir>), interior-fitted\n"
        "                                   geodesic voxel binding (geodesic/humanoid/quadruped/arm),\n"
        "                                   or medial-axis extraction (medial), compiling .flrig v2\n"
        "  bind_geodesic [res] [p] [smooth] Bind active mesh to skeleton via sparse geodesic voxels + CoR\n"
        "  constrain <dist|gear|hinge> a b v [min] [max] Add & solve closed-loop RigConstraint\n"
        "  build_flrig [name]               Compile skeleton + IBMs + DOFs + IK + constraints to .flrig v2\n"
        "  save_flrig <path>                Serialize compiled .flrig v2 rig binary to disk\n"
        "  save_glb <path>                  Export skinned .glb with joint hierarchy, NativeSkin & IBMs\n"
        "  ik_sdls <x> <y> <z>              Solve Buss & Kim SDLS Jacobian IK + SVD null-space posture\n"
        "  ik_fabrik <x> <y> <z> [cone_deg] Solve swing-cone FABRIK preserving exact bone lengths\n"
        "  quadruped_gait <trot|gallop> <p> Build 15-link 3D quadruped rig posed at gait phase p in [0,1]\n"
        "  gear <ratio> <theta_a_deg>       Solve XPBD gear coupler (theta_b = ratio * theta_a)\n"
        "  piston <target> <min> <max>      Solve XPBD hydraulic telescoping piston actuator\n"
        "  tendon <max_len>                 Solve XPBD 2-pulley spatial tension-only tendon\n"
        "  inertialize <x0> <v0> <dur> <t>  Evaluate Bollo quintic zero-overshoot inertializer\n"
        "  inertia <box|cyl> <w> <h> <d> [rho] Compute Blow & Binstock exact mass + principal inertia\n"
    )


def _split_char(s: String, sep: UInt8) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var start = 0
    for i in range(len(b)):
        if b[i] == sep:
            out.append(String(s[byte=start:i]))
            start = i + 1
    out.append(String(s[byte=start:len(b)]))
    return out^


def _tokenize_ws(s: String) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var start = -1
    for i in range(len(b)):
        var c = b[i]
        var is_ws = c == 32 or c == 9 or c == 10 or c == 13
        if not is_ws:
            if start < 0:
                start = i
        elif start >= 0:
            out.append(String(s[byte=start:i]))
            start = -1
    if start >= 0:
        out.append(String(s[byte=start:len(b)]))
    return out^


def _to_f32(s: String, fallback: Float32) -> Float32:
    try:
        return Float32(Float64(s))
    except:
        return fallback


def _to_int(s: String, fallback: Int) -> Int:
    try:
        return Int(s)
    except:
        return fallback


def _build_quadruped_pose(gait: String, phase: Float32, mut res: RigPipeResult):
    """Builds a 15-link 3D quadruped skeleton posed with 4-leg analytic 2-bone IK."""
    res.joints.clear()
    res.edges_a.clear()
    res.edges_b.clear()
    var is_gallop = gait == "gallop"
    var bob = Float32(0.06) * sin(phase * _TAU * (Float32(1.0) if is_gallop else Float32(2.0)))
    var pitch = Float32(0.08) * cos(phase * _TAU) if is_gallop else Float32(0.0)

    # Spine nodes: 0=pelvis, 1=spine, 2=chest, 3=neck, 4=head, 5=tail_mid, 6=tail_tip
    var pelvis = Vec3(-0.45, 0.72 + bob - pitch, 0.0)
    var spine = Vec3(0.0, 0.75 + bob, 0.0)
    var chest = Vec3(0.45, 0.74 + bob + pitch, 0.0)
    var neck = Vec3(0.68, 0.94 + bob + pitch, 0.0)
    var head = Vec3(0.88, 1.00 + bob + pitch, 0.0)
    var tail1 = Vec3(-0.70, 0.78 + bob + Float32(0.05) * sin(phase * _TAU), 0.0)
    var tail2 = Vec3(-0.92, 0.84 + bob + Float32(0.09) * cos(phase * _TAU), 0.0)

    res.joints.append(pelvis); res.joints.append(spine); res.joints.append(chest)
    res.joints.append(neck); res.joints.append(head); res.joints.append(tail1); res.joints.append(tail2)
    res.edges_a.append(0); res.edges_b.append(1)
    res.edges_a.append(1); res.edges_b.append(2)
    res.edges_a.append(2); res.edges_b.append(3)
    res.edges_a.append(3); res.edges_b.append(4)
    res.edges_a.append(0); res.edges_b.append(5)
    res.edges_a.append(5); res.edges_b.append(6)

    # 4 legs: FL, FR, RL, RR (phase offsets: trot = [0, 0.5, 0.5, 0], rotary gallop = [0, 0.18, 0.52, 0.70])
    var offsets = [
        Float32(0.0),
        Float32(0.18) if is_gallop else Float32(0.50),
        Float32(0.52) if is_gallop else Float32(0.50),
        Float32(0.70) if is_gallop else Float32(0.0),
    ]
    var roots = [
        chest + Vec3(0.0, -0.06, 0.16),
        chest + Vec3(0.0, -0.06, -0.16),
        pelvis + Vec3(0.0, -0.06, 0.16),
        pelvis + Vec3(0.0, -0.06, -0.16),
    ]
    var root_parent = [2, 2, 0, 0]
    var upper_l = Float32(0.42)
    var lower_l = Float32(0.42)
    var stride = Float32(0.48) if is_gallop else Float32(0.32)
    var lift_h = Float32(0.20) if is_gallop else Float32(0.12)

    var max_res = Float32(0.0)
    for li in range(4):
        var lp = (phase + offsets[li])
        lp = lp - Float32(Int(lp))
        var swing_x = cos(lp * _TAU) * (stride * Float32(0.5))
        var lift_y = max(Float32(0.0), sin(lp * _TAU)) * lift_h
        var foot_tgt = Vec3(roots[li].x + swing_x, lift_y, roots[li].z)
        var pole = Vec3(-0.4, 0.0, 0.0) if li < 2 else Vec3(0.4, 0.0, 0.0)
        var sol = solve_two_bone_positions(roots[li], upper_l, lower_l, foot_tgt, pole)
        var err = (sol[1] - foot_tgt).length()
        if err > max_res:
            max_res = err
        var idx_hip = len(res.joints)
        res.joints.append(roots[li])
        res.joints.append(sol[0])
        res.joints.append(sol[1])
        res.edges_a.append(root_parent[li]); res.edges_b.append(idx_hip)
        res.edges_a.append(idx_hip); res.edges_b.append(idx_hip + 1)
        res.edges_a.append(idx_hip + 1); res.edges_b.append(idx_hip + 2)
    res.residual = max_res


def _build_template_skeleton(
    kind: String,
    mut bones: List[RigBoneSegment],
    mut rig: FrigRigDef,
    mut res: RigPipeResult,
):
    """Populates a template humanoid/quadruped/arm skeleton with DOF limits & IK chains."""
    bones.clear()
    res.joints.clear()
    res.edges_a.clear()
    res.edges_b.clear()
    rig = FrigRigDef()
    rig.name = kind + "_rig"

    if kind == "arm":
        bones.append(RigBoneSegment("root", -1, Vec3(0.0, 0.0, 0.0), Vec3(0.35, 0.0, 0.0), Float32(0.06)))
        bones.append(RigBoneSegment("upper_arm", 0, Vec3(0.35, 0.0, 0.0), Vec3(0.70, 0.0, 0.0), Float32(0.05)))
        bones.append(RigBoneSegment("forearm", 1, Vec3(0.70, 0.0, 0.0), Vec3(1.05, 0.0, 0.0), Float32(0.045)))
        bones.append(RigBoneSegment("hand", 2, Vec3(1.05, 0.0, 0.0), Vec3(1.22, 0.0, 0.0), Float32(0.04)))
        rig.ik_chains.append(
            FrigIkChainDef("arm_ik", "upper_arm", "forearm", "hand", Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM)
        )
    elif kind == "quadruped":
        bones.append(RigBoneSegment("pelvis", -1, Vec3(-0.35, 0.72, 0.0), Vec3(0.0, 0.74, 0.0), Float32(0.11)))
        bones.append(RigBoneSegment("chest", 0, Vec3(0.0, 0.74, 0.0), Vec3(0.35, 0.74, 0.0), Float32(0.11)))
        bones.append(RigBoneSegment("head", 1, Vec3(0.35, 0.74, 0.0), Vec3(0.62, 0.92, 0.0), Float32(0.09)))
        bones.append(RigBoneSegment("fl_upper", 1, Vec3(0.30, 0.68, 0.14), Vec3(0.30, 0.36, 0.14), Float32(0.07)))
        bones.append(RigBoneSegment("fl_lower", 3, Vec3(0.30, 0.36, 0.14), Vec3(0.30, 0.04, 0.14), Float32(0.06)))
        bones.append(RigBoneSegment("fr_upper", 1, Vec3(0.30, 0.68, -0.14), Vec3(0.30, 0.36, -0.14), Float32(0.07)))
        bones.append(RigBoneSegment("fr_lower", 5, Vec3(0.30, 0.36, -0.14), Vec3(0.30, 0.04, -0.14), Float32(0.06)))
        bones.append(RigBoneSegment("rl_upper", 0, Vec3(-0.30, 0.68, 0.14), Vec3(-0.30, 0.36, 0.14), Float32(0.07)))
        bones.append(RigBoneSegment("rl_lower", 7, Vec3(-0.30, 0.36, 0.14), Vec3(-0.30, 0.04, 0.14), Float32(0.06)))
        bones.append(RigBoneSegment("rr_upper", 0, Vec3(-0.30, 0.68, -0.14), Vec3(-0.30, 0.36, -0.14), Float32(0.07)))
        bones.append(RigBoneSegment("rr_lower", 9, Vec3(-0.30, 0.36, -0.14), Vec3(-0.30, 0.04, -0.14), Float32(0.06)))
        rig.ik_chains.append(FrigIkChainDef("fl_leg", "chest", "fl_upper", "fl_lower", Vec3(-1.0, 0.0, 0.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG))
        rig.ik_chains.append(FrigIkChainDef("fr_leg", "chest", "fr_upper", "fr_lower", Vec3(-1.0, 0.0, 0.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG))
        rig.ik_chains.append(FrigIkChainDef("rl_leg", "pelvis", "rl_upper", "rl_lower", Vec3(1.0, 0.0, 0.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG))
        rig.ik_chains.append(FrigIkChainDef("rr_leg", "pelvis", "rr_upper", "rr_lower", Vec3(1.0, 0.0, 0.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG))
    else:
        # Standard humanoid biped matching procedural biped mesh bounds
        bones.append(RigBoneSegment("pelvis", -1, Vec3(0.0, 0.92, 0.0), Vec3(0.0, 1.14, 0.0), Float32(0.11)))
        bones.append(RigBoneSegment("spine", 0, Vec3(0.0, 1.14, 0.0), Vec3(0.0, 1.44, 0.0), Float32(0.11)))
        bones.append(RigBoneSegment("head", 1, Vec3(0.0, 1.44, 0.0), Vec3(0.0, 1.72, 0.0), Float32(0.09)))
        bones.append(RigBoneSegment("left_upper_leg", 0, Vec3(-0.18, 0.90, 0.0), Vec3(-0.18, 0.48, 0.0), Float32(0.08)))
        bones.append(RigBoneSegment("left_lower_leg", 3, Vec3(-0.18, 0.48, 0.0), Vec3(-0.18, 0.05, 0.0), Float32(0.07)))
        bones.append(RigBoneSegment("right_upper_leg", 0, Vec3(0.18, 0.90, 0.0), Vec3(0.18, 0.48, 0.0), Float32(0.08)))
        bones.append(RigBoneSegment("right_lower_leg", 5, Vec3(0.18, 0.48, 0.0), Vec3(0.18, 0.05, 0.0), Float32(0.07)))
        bones.append(RigBoneSegment("left_arm", 1, Vec3(-0.22, 1.38, 0.0), Vec3(-0.62, 1.38, 0.0), Float32(0.06)))
        bones.append(RigBoneSegment("right_arm", 1, Vec3(0.22, 1.38, 0.0), Vec3(0.62, 1.38, 0.0), Float32(0.06)))
        rig.ik_chains.append(
            FrigIkChainDef("left_leg", "pelvis", "left_upper_leg", "left_lower_leg", Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG)
        )
        rig.ik_chains.append(
            FrigIkChainDef("right_leg", "pelvis", "right_upper_leg", "right_lower_leg", Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG)
        )

    for bi in range(len(bones)):
        ref bn = bones[bi]
        res.joints.append(bn.head)
        if bn.parent >= 0 and bn.parent < bi:
            res.edges_a.append(bn.parent)
            res.edges_b.append(bi)
        var par_pos = bones[bn.parent].head if (bn.parent >= 0 and bn.parent < len(bones)) else Vec3()
        var local_t = bn.head - par_pos
        var axis_local = (bn.tail - bn.head).normalized()
        if axis_local.length_squared() < Float32(1.0e-6):
            axis_local = Vec3(0.0, 1.0, 0.0)
        var jd = FrigJointDef(bn.name, bn.parent, local_t, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        if bn.parent >= 0:
            jd.set_dof_limits(Float32(1.35), Float32(1.35), Float32(-0.75), Float32(0.75), axis_local)
        rig.joints.append(jd^)


def _bones_from_res_joints(res: RigPipeResult) -> List[RigBoneSegment]:
    var bones = List[RigBoneSegment]()
    var n = len(res.joints)
    if n < 2:
        return bones^
    for i in range(n - 1):
        bones.append(
            RigBoneSegment(
                "bone_" + String(i),
                i - 1,
                res.joints[i],
                res.joints[i + 1],
                Float32(0.06),
            )
        )
    return bones^


def _starts_with(s: String, prefix: String) -> Bool:
    var sb = s.as_bytes()
    var pb = prefix.as_bytes()
    if len(pb) > len(sb):
        return False
    for i in range(len(pb)):
        if sb[i] != pb[i]:
            return False
    return True


def _is_reeb_limb_name(name: String) -> Bool:
    return _starts_with(name, "reeb_limb_") or _starts_with(name, "reeb_branch_")


def _compute_mesh_cor(mesh: NativeMesh, pool_address: Int = 0) -> List[Float32]:
    """Computes bind-space Center-of-Rotation pivots using full 8-influence `compute_cor_n`
    when `joints_extra`/`weights_extra` are present, otherwise 4-influence `compute_cor`."""
    var vc = mesh.vertex_count()
    if vc == 0 or len(mesh.indices) < 3 or len(mesh.joints) < vc * 4 or len(mesh.weights) < vc * 4:
        return List[Float32]()
    if mesh.has_extra_influences():
        var j8 = List[UInt16](length=vc * 8, fill=UInt16(0))
        var w8 = List[Float32](length=vc * 8, fill=Float32(0.0))
        for i in range(vc):
            for k in range(4):
                j8[i * 8 + k] = mesh.joints[i * 4 + k]
                w8[i * 8 + k] = mesh.weights[i * 4 + k]
                j8[i * 8 + 4 + k] = mesh.joints_extra[i * 4 + k]
                w8[i * 8 + 4 + k] = mesh.weights_extra[i * 4 + k]
        return compute_cor_n(mesh.positions, mesh.indices, j8, w8, 8, pool_address=pool_address)
    return compute_cor(mesh.positions, mesh.indices, mesh.joints, mesh.weights, pool_address=pool_address)


struct _UnifiedSkinMap(Copyable, Movable):
    """Canonical unified joint table merged across ALL `NativeModel.skins[0..N-1]`,
    preserving per-joint inverse-bind matrices and per-skin local->unified remap tables."""
    var unified_joints: List[Int]
    var unified_ibms: List[Mat4]
    var unified_has_ibm: List[Bool]
    var skin_joint_remap: List[List[Int]]
    var primary_name: String

    def __init__(out self):
        self.unified_joints = List[Int]()
        self.unified_ibms = List[Mat4]()
        self.unified_has_ibm = List[Bool]()
        self.skin_joint_remap = List[List[Int]]()
        self.primary_name = String()


def _build_unified_skin(mdl: NativeModel) -> _UnifiedSkinMap:
    """Merges unique skeleton nodes across all `mdl.skins[0..N-1]` into a single canonical
    joint list, mapping each skin's local joint indices into `[0 .. len(unified_joints) - 1]`
    and preserving each joint's authored finite `inverse_bind` matrix."""
    var out = _UnifiedSkinMap()
    var n_skins = len(mdl.skins)
    if n_skins == 0:
        return out^
    var n_nodes = len(mdl.nodes)
    var node_to_unified = List[Int](length=n_nodes, fill=-1)
    for si in range(n_skins):
        ref sk = mdl.skins[si]
        if out.primary_name.byte_length() == 0 and sk.name.byte_length() > 0:
            out.primary_name = sk.name
        var nj_s = len(sk.joints)
        var remap = List[Int](capacity=nj_s)
        var has_ib_buf = len(sk.inverse_bind) >= nj_s * 16
        for lj in range(nj_s):
            var nid = sk.joints[lj]
            var uj = -1
            if nid >= 0 and nid < n_nodes:
                uj = node_to_unified[nid]
            else:
                for k in range(len(out.unified_joints)):
                    if out.unified_joints[k] == nid:
                        uj = k
                        break
            if uj < 0:
                uj = len(out.unified_joints)
                out.unified_joints.append(nid)
                out.unified_ibms.append(Mat4())
                out.unified_has_ibm.append(False)
                if nid >= 0 and nid < n_nodes:
                    node_to_unified[nid] = uj
            remap.append(uj)
            if has_ib_buf and not out.unified_has_ibm[uj]:
                var ok_ib = True
                var norm_sq = Float32(0.0)
                for c in range(16):
                    var v = sk.inverse_bind[lj * 16 + c]
                    if not isfinite(v):
                        ok_ib = False
                        break
                    norm_sq += v * v
                if ok_ib and norm_sq > Float32(1.0e-6):
                    for c in range(16):
                        out.unified_ibms[uj].values[c] = sk.inverse_bind[lj * 16 + c]
                    out.unified_has_ibm[uj] = True
        out.skin_joint_remap.append(remap^)
    return out^


@always_inline
def _remap_skin_joint(skin_map: _UnifiedSkinMap, skin_idx: Int, local_j: UInt16, weight: Float32) -> UInt16:
    if skin_idx >= 0 and skin_idx < len(skin_map.skin_joint_remap):
        ref remap = skin_map.skin_joint_remap[skin_idx]
        var li = Int(local_j)
        if li >= 0 and li < len(remap):
            return UInt16(remap[li])
    if weight == Float32(0.0) and len(skin_map.unified_joints) > 0:
        return UInt16(0)
    return local_j


def _merge_world_baked_meshes(mut mdl: NativeModel) -> NativeMesh:
    """Bakes and merges ALL mesh instances of `mdl` into world space, preserving normals, UVs,
    8-influence skinning (`joints`/`weights` + `joints_extra`/`weights_extra`) with unified
    multi-skin joint remapping across `mdl.skins[0..N-1]`, and CoR pivots."""
    var inst_mesh = List[Int]()
    var inst_xf = List[Mat4]()
    var inst_skin = List[Int]()
    if len(mdl.nodes) > 0:
        var wxf = mdl.global_transforms()
        for n in range(len(mdl.nodes)):
            var ms = mdl.nodes[n].mesh_indices.copy()
            if len(ms) == 0 and mdl.nodes[n].mesh >= 0:
                ms.append(mdl.nodes[n].mesh)
            for mi in ms:
                if mi >= 0 and mi < len(mdl.meshes):
                    inst_mesh.append(mi)
                    inst_xf.append(wxf[n].copy())
                    var eff_s = mdl.nodes[n].skin if mdl.nodes[n].skin >= 0 else mdl.meshes[mi].skin
                    inst_skin.append(eff_s)
    if len(inst_mesh) == 0:
        for mi in range(len(mdl.meshes)):
            inst_mesh.append(mi)
            inst_xf.append(Mat4())
            inst_skin.append(mdl.meshes[mi].skin)
    var k_count = len(inst_mesh)
    if k_count == 0:
        return NativeMesh()

    var skin_map = _build_unified_skin(mdl)
    var has_unified_skin = len(skin_map.unified_joints) > 0

    var baked = List[NativeMesh](capacity=k_count)
    var any_normals = False
    var any_uvs = False
    var any_skin = False
    var any_extra = False
    var any_colors = False
    var all_centers = True
    var total_v = 0
    var total_idx = 0
    for k in range(k_count):
        var bm = bake_mesh_instance(mdl.meshes[inst_mesh[k]], inst_xf[k])
        var nv = bm.vertex_count()
        total_v += nv
        total_idx += len(bm.indices)
        if len(bm.normals) >= nv * 3 and nv > 0:
            any_normals = True
        if len(bm.texcoords) >= nv * 2 and nv > 0:
            any_uvs = True
        if len(bm.joints) >= nv * 4 and len(bm.weights) >= nv * 4 and nv > 0:
            any_skin = True
        if bm.has_extra_influences():
            any_extra = True
        if len(bm.colors) >= nv * 4 and nv > 0:
            any_colors = True
        if len(bm.centers) != nv * 3:
            all_centers = False
        baked.append(bm^)

    if k_count == 1:
        var single = baked[0].copy()
        var s0 = inst_skin[0]
        if has_unified_skin and s0 >= 0:
            var nv0 = single.vertex_count()
            if len(single.joints) >= nv0 * 4 and len(single.weights) >= nv0 * 4:
                for i in range(nv0 * 4):
                    single.joints[i] = _remap_skin_joint(skin_map, s0, single.joints[i], single.weights[i])
            if single.has_extra_influences():
                for i in range(nv0 * 4):
                    single.joints_extra[i] = _remap_skin_joint(
                        skin_map, s0, single.joints_extra[i], single.weights_extra[i]
                    )
            single.skin = 0
        if all_centers and len(single.centers) == single.vertex_count() * 3:
            ref xf0 = inst_xf[0]
            for vi in range(single.vertex_count()):
                var cp = xf0.transform_point(
                    Vec3(single.centers[vi * 3], single.centers[vi * 3 + 1], single.centers[vi * 3 + 2])
                )
                single.centers[vi * 3] = cp.x
                single.centers[vi * 3 + 1] = cp.y
                single.centers[vi * 3 + 2] = cp.z
        return single^

    var out = NativeMesh()
    out.skin = 0 if (any_skin and has_unified_skin) else baked[0].skin
    out.positions = List[Float32](capacity=total_v * 3)
    out.indices = List[Int](capacity=total_idx)
    if any_normals:
        out.normals = List[Float32](capacity=total_v * 3)
    if any_uvs:
        out.texcoords = List[Float32](capacity=total_v * 2)
    if any_colors:
        out.colors = List[UInt8](capacity=total_v * 4)
    if any_skin:
        out.joints = List[UInt16](capacity=total_v * 4)
        out.weights = List[Float32](capacity=total_v * 4)
    if any_extra:
        out.joints_extra = List[UInt16](capacity=total_v * 4)
        out.weights_extra = List[Float32](capacity=total_v * 4)
    if all_centers and total_v > 0:
        out.centers = List[Float32](capacity=total_v * 3)

    for k in range(k_count):
        ref bm = baked[k]
        ref xfk = inst_xf[k]
        var eff_s = inst_skin[k]
        var vbase = len(out.positions) // 3
        var nv = bm.vertex_count()
        if out.skin < 0 and bm.skin >= 0:
            out.skin = 0 if has_unified_skin else bm.skin
        for i in range(nv * 3):
            out.positions.append(bm.positions[i])
        for idx in bm.indices:
            out.indices.append(vbase + idx)
        if any_normals:
            if len(bm.normals) >= nv * 3:
                for i in range(nv * 3):
                    out.normals.append(bm.normals[i])
            else:
                for _ in range(nv):
                    out.normals.append(Float32(0.0))
                    out.normals.append(Float32(1.0))
                    out.normals.append(Float32(0.0))
        if any_uvs:
            if len(bm.texcoords) >= nv * 2:
                for i in range(nv * 2):
                    out.texcoords.append(bm.texcoords[i])
            else:
                for _ in range(nv * 2):
                    out.texcoords.append(Float32(0.0))
        if any_colors:
            if len(bm.colors) >= nv * 4:
                for i in range(nv * 4):
                    out.colors.append(bm.colors[i])
            else:
                for _ in range(nv * 4):
                    out.colors.append(UInt8(255))
        if any_skin:
            if len(bm.joints) >= nv * 4 and len(bm.weights) >= nv * 4:
                for i in range(nv * 4):
                    var w = bm.weights[i]
                    var mj = _remap_skin_joint(skin_map, eff_s, bm.joints[i], w) if has_unified_skin else bm.joints[i]
                    out.joints.append(mj)
                    out.weights.append(w)
            else:
                for _ in range(nv):
                    out.joints.append(UInt16(0))
                    out.joints.append(UInt16(0))
                    out.joints.append(UInt16(0))
                    out.joints.append(UInt16(0))
                    out.weights.append(Float32(1.0))
                    out.weights.append(Float32(0.0))
                    out.weights.append(Float32(0.0))
                    out.weights.append(Float32(0.0))
        if any_extra:
            if bm.has_extra_influences():
                for i in range(nv * 4):
                    var w = bm.weights_extra[i]
                    var mj = (
                        _remap_skin_joint(skin_map, eff_s, bm.joints_extra[i], w)
                        if has_unified_skin
                        else bm.joints_extra[i]
                    )
                    out.joints_extra.append(mj)
                    out.weights_extra.append(w)
            else:
                for _ in range(nv * 4):
                    out.joints_extra.append(UInt16(0))
                    out.weights_extra.append(Float32(0.0))
        if all_centers and total_v > 0:
            for vi in range(nv):
                var cp = xfk.transform_point(
                    Vec3(bm.centers[vi * 3], bm.centers[vi * 3 + 1], bm.centers[vi * 3 + 2])
                )
                out.centers.append(cp.x)
                out.centers.append(cp.y)
                out.centers.append(cp.z)
    return out^


def _auto_generate_reeb_ik_chains(mut rig: FrigRigDef):
    """Auto-generates `FrigIkChainDef` 2-bone IK chains with pole-vector heuristics AND
    explicit spatial roles (`FRIG_IK_ROLE_LEG`/`ARM`/`SPINE`/`TAIL`) for all 2+ bone
    `reeb_limb_*` / `reeb_branch_*` subtrees extracted by Reeb medial-axis rigging."""
    var nj = len(rig.joints)
    if nj < 3:
        return
    # World positions of each joint by accumulating parent translations
    var j_world = List[Vec3](length=nj, fill=Vec3())
    for i in range(nj):
        var p = Vec3()
        var cur = i
        var iteration_guard = 0
        while cur >= 0 and cur < nj and iteration_guard < nj:
            p = p + rig.joints[cur].translation
            cur = rig.joints[cur].parent_index
            iteration_guard += 1
        j_world[i] = p

    var y_min = j_world[0].y
    var y_max = j_world[0].y
    for i in range(1, nj):
        y_min = min(y_min, j_world[i].y)
        y_max = max(y_max, j_world[i].y)
    var y_span = max(Float32(1.0e-4), y_max - y_min)

    # Build child lists
    var children = List[List[Int]](capacity=nj)
    for _ in range(nj):
        children.append(List[Int]())
    for i in range(nj):
        var par = rig.joints[i].parent_index
        if par >= 0 and par < nj:
            children[par].append(i)

    # Longest downward path from each node (bottom-up over topological depth via iterative relaxation)
    var best_len = List[Int](length=nj, fill=1)
    var best_child = List[Int](length=nj, fill=-1)
    for _ in range(nj):
        var changed = False
        for u in range(nj):
            for ci in range(len(children[u])):
                var v = children[u][ci]
                if best_len[v] + 1 > best_len[u]:
                    best_len[u] = best_len[v] + 1
                    best_child[u] = v
                    changed = True
        if not changed:
            break

    for ji in range(nj):
        ref jdef = rig.joints[ji]
        if not _is_reeb_limb_name(jdef.name):
            continue
        var par = jdef.parent_index
        if par >= 0 and par < nj and _is_reeb_limb_name(rig.joints[par].name):
            continue  # Interior node of an already-rooted Reeb limb/branch subtree

        var chain = List[Int]()
        var cur = ji
        var iteration_guard = 0
        while cur >= 0 and cur < nj and iteration_guard < nj:
            chain.append(cur)
            cur = best_child[cur]
            iteration_guard += 1
        var clen = len(chain)
        if clen < 2:
            continue

        var root_idx: Int
        var mid_idx: Int
        var end_idx: Int
        if clen >= 3:
            root_idx = chain[0]
            mid_idx = chain[clen // 2]
            end_idx = chain[clen - 1]
        else:
            if par >= 0 and par < nj:
                root_idx = par
                mid_idx = chain[0]
                end_idx = chain[1]
            else:
                continue

        if root_idx == mid_idx or mid_idx == end_idx or root_idx == end_idx:
            continue
        var r_name = rig.joints[root_idx].name
        var m_name = rig.joints[mid_idx].name
        var e_name = rig.joints[end_idx].name

        # Deduplicate against existing IK chains
        var exists = False
        for ci in range(len(rig.ik_chains)):
            ref ex = rig.ik_chains[ci]
            if ex.root_joint == r_name and ex.mid_joint == m_name and ex.end_joint == e_name:
                exists = True
                break
        if exists:
            continue

        # Spatial semantic role classification (lower-extremity LEG vs upper-extremity ARM vs SPINE vs TAIL)
        var p_root = j_world[root_idx]
        var p_mid = j_world[mid_idx]
        var p_end = j_world[end_idx]
        var d_re = p_end - p_root
        var u_re = d_re.normalized() if d_re.length_squared() > Float32(1.0e-6) else Vec3(0.0, -1.0, 0.0)
        var root_h = (p_root.y - y_min) / y_span
        var end_h = (p_end.y - y_min) / y_span
        var ax = abs(u_re.x)
        var ay = abs(u_re.y)
        var az = abs(u_re.z)

        var role: Int
        if p_end.y < p_root.y and u_re.y < Float32(-0.35) and end_h <= Float32(0.35) and root_h <= Float32(0.75):
            role = FRIG_IK_ROLE_LEG
        elif u_re.y > Float32(0.55) and ay >= ax and ay >= az:
            role = FRIG_IK_ROLE_SPINE
        elif (
            root_h >= Float32(0.42)
            and end_h > Float32(0.30)
            and ay < Float32(0.75)
            and (ax >= az * Float32(0.8) or ax >= Float32(0.35))
        ):
            role = FRIG_IK_ROLE_ARM
        else:
            role = FRIG_IK_ROLE_TAIL

        # Geometric pole-vector heuristic: prefer natural pre-bend; fallback to role orientation
        var pole = Vec3(0.0, 0.0, 1.0)
        if d_re.length_squared() > Float32(1.0e-6):
            var bend = (p_mid - p_root) - u_re * (p_mid - p_root).dot(u_re)
            if bend.length() > Float32(0.015):
                pole = bend.normalized()
            elif role == FRIG_IK_ROLE_LEG:
                pole = Vec3(0.0, 0.0, 1.0)
            elif role == FRIG_IK_ROLE_ARM:
                pole = Vec3(0.0, 0.0, -1.0)
            else:
                var up_p = Vec3(0.0, 1.0, 0.0) - u_re * u_re.y
                pole = up_p.normalized() if up_p.length_squared() > Float32(1.0e-6) else Vec3(0.0, 0.0, 1.0)
        rig.ik_chains.append(
            FrigIkChainDef(jdef.name + "_ik", r_name, m_name, e_name, pole, FRIG_IK_TWO_BONE, role)
        )


def _rig_is_descendant(rig: FrigRigDef, anc: Int, desc: Int) -> Bool:
    var nj = len(rig.joints)
    if anc < 0 or anc >= nj or desc < 0 or desc >= nj or anc == desc:
        return False
    var cur = rig.joints[desc].parent_index
    var iteration_guard = 0
    while cur >= 0 and cur < nj and iteration_guard < nj:
        if cur == anc:
            return True
        cur = rig.joints[cur].parent_index
        iteration_guard += 1
    return False


def _append_ik_chain_unique(
    mut rig: FrigRigDef,
    name: String,
    r_idx: Int,
    m_idx: Int,
    e_idx: Int,
    pole: Vec3,
    chain_kind: Int,
    role: Int,
) -> Bool:
    var nj = len(rig.joints)
    if r_idx < 0 or r_idx >= nj or m_idx < 0 or m_idx >= nj or e_idx < 0 or e_idx >= nj:
        return False
    if r_idx == m_idx or m_idx == e_idx or r_idx == e_idx:
        return False
    if not _rig_is_descendant(rig, r_idx, m_idx) or not _rig_is_descendant(rig, m_idx, e_idx):
        return False
    var r_name = rig.joints[r_idx].name
    var m_name = rig.joints[m_idx].name
    var e_name = rig.joints[e_idx].name
    for ci in range(len(rig.ik_chains)):
        ref ex = rig.ik_chains[ci]
        if (ex.root_joint == r_name and ex.mid_joint == m_name and ex.end_joint == e_name) or ex.name == name:
            return False
    rig.ik_chains.append(FrigIkChainDef(name, r_name, m_name, e_name, pole, chain_kind, role))
    return True


def auto_generate_humanoid_ik_chains(mut rig: FrigRigDef) -> Int:
    """Runs `detect_humanoid_roles` on `rig.joints` to emit explicit `FRIG_IK_ROLE_LEG`,
    `FRIG_IK_ROLE_ARM`, and `FRIG_IK_ROLE_SPINE` `FrigIkChainDef` chains for humanoid rigs
    (e.g. `autorig mia`, `autorig unirig`, or skinned humanoid `.glb`)."""
    var nj = len(rig.joints)
    if nj < 4:
        return 0

    # Topological order for RetargetSkeleton (parents precede children)
    var done = List[Bool](length=nj, fill=False)
    var order = List[Int](capacity=nj)
    var orig_to_rsk = List[Int](length=nj, fill=-1)
    for _ in range(nj):
        var progressed = False
        for i in range(nj):
            if done[i]:
                continue
            var p = rig.joints[i].parent_index
            if p < 0 or p >= nj or done[p]:
                orig_to_rsk[i] = len(order)
                order.append(i)
                done[i] = True
                progressed = True
        if not progressed:
            break
    if len(order) < 4:
        return 0

    var rsk = RetargetSkeleton()
    for k in range(len(order)):
        var oi = order[k]
        ref jd = rig.joints[oi]
        var rp = orig_to_rsk[jd.parent_index] if (jd.parent_index >= 0 and jd.parent_index < nj) else -1
        _ = rsk.add(jd.name, rp, jd.translation, jd.rotation)

    var hmap = detect_humanoid_roles(rsk)
    if hmap.mapped() < 5:
        return 0

    var world_p = List[Vec3]()
    var world_r = List[Quat]()
    rsk.rest_world(world_p, world_r)

    var added = 0
    var hips_r = hmap.joint[R_HIPS]
    var spine_r = hmap.joint[R_SPINE]
    var chest_r = hmap.joint[R_CHEST]
    var head_r = hmap.joint[R_HEAD]

    # Left leg (prefer upper_leg -> lower_leg -> foot; fallback hips -> upper_leg -> lower_leg)
    var l_ul = hmap.joint[R_L_UPPER_LEG]
    var l_ll = hmap.joint[R_L_LOWER_LEG]
    var l_ft = hmap.joint[R_L_FOOT]
    if l_ul >= 0 and l_ll >= 0 and l_ft >= 0 and world_p[l_ft].y < world_p[l_ul].y:
        if _append_ik_chain_unique(
            rig, "left_leg_ik", order[l_ul], order[l_ll], order[l_ft], Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG
        ):
            added += 1
    elif hips_r >= 0 and l_ul >= 0 and l_ll >= 0 and world_p[l_ll].y < world_p[hips_r].y:
        if _append_ik_chain_unique(
            rig, "left_leg_ik", order[hips_r], order[l_ul], order[l_ll], Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG
        ):
            added += 1

    # Right leg
    var r_ul = hmap.joint[R_R_UPPER_LEG]
    var r_ll = hmap.joint[R_R_LOWER_LEG]
    var r_ft = hmap.joint[R_R_FOOT]
    if r_ul >= 0 and r_ll >= 0 and r_ft >= 0 and world_p[r_ft].y < world_p[r_ul].y:
        if _append_ik_chain_unique(
            rig, "right_leg_ik", order[r_ul], order[r_ll], order[r_ft], Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG
        ):
            added += 1
    elif hips_r >= 0 and r_ul >= 0 and r_ll >= 0 and world_p[r_ll].y < world_p[hips_r].y:
        if _append_ik_chain_unique(
            rig, "right_leg_ik", order[hips_r], order[r_ul], order[r_ll], Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG
        ):
            added += 1

    # Left arm (upper_arm -> lower_arm -> hand)
    var l_ua = hmap.joint[R_L_UPPER_ARM]
    var l_la = hmap.joint[R_L_LOWER_ARM]
    var l_ha = hmap.joint[R_L_HAND]
    if l_ua >= 0 and l_la >= 0 and l_ha >= 0:
        if _append_ik_chain_unique(
            rig, "left_arm_ik", order[l_ua], order[l_la], order[l_ha], Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM
        ):
            added += 1

    # Right arm (upper_arm -> lower_arm -> hand)
    var r_ua = hmap.joint[R_R_UPPER_ARM]
    var r_la = hmap.joint[R_R_LOWER_ARM]
    var r_ha = hmap.joint[R_R_HAND]
    if r_ua >= 0 and r_la >= 0 and r_ha >= 0:
        if _append_ik_chain_unique(
            rig, "right_arm_ik", order[r_ua], order[r_la], order[r_ha], Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM
        ):
            added += 1

    # Spine (hips -> chest/spine -> head) routed as FRIG_IK_FULL_BODY with FRIG_IK_ROLE_SPINE
    var sp_mid = chest_r if chest_r >= 0 else spine_r
    if hips_r >= 0 and sp_mid >= 0 and head_r >= 0:
        if _append_ik_chain_unique(
            rig, "spine_ik", order[hips_r], order[sp_mid], order[head_r], Vec3(0.0, 0.0, 1.0), FRIG_IK_FULL_BODY, FRIG_IK_ROLE_SPINE
        ):
            added += 1
    elif hips_r >= 0 and spine_r >= 0 and chest_r >= 0:
        if _append_ik_chain_unique(
            rig, "spine_ik", order[hips_r], order[spine_r], order[chest_r], Vec3(0.0, 0.0, 1.0), FRIG_IK_FULL_BODY, FRIG_IK_ROLE_SPINE
        ):
            added += 1

    return added


def _find_rig_joint_idx(rig: FrigRigDef, name: String) -> Int:
    for i in range(len(rig.joints)):
        if rig.joints[i].name == name:
            return i
    return -1


def _local_bone_axis_for_joint(
    rig: FrigRigDef,
    ji: Int,
    orig_to_rsk: List[Int],
    world_p: List[Vec3],
    world_r: List[Quat],
) -> Vec3:
    var nj = len(rig.joints)
    var r_ji = orig_to_rsk[ji] if (ji >= 0 and ji < nj) else -1
    if r_ji >= 0:
        for cj in range(nj):
            if rig.joints[cj].parent_index == ji and orig_to_rsk[cj] >= 0:
                var diff = world_p[orig_to_rsk[cj]] - world_p[r_ji]
                if diff.length_squared() > Float32(1.0e-8):
                    return world_r[r_ji].normalized().conjugate().rotate(diff.normalized()).normalized()
    if ji >= 0 and ji < nj and rig.joints[ji].twist_axis.length_squared() > Float32(1.0e-8):
        return rig.joints[ji].twist_axis.normalized()
    return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))


def calibrate_anatomical_dof_limits(mut rig: FrigRigDef) -> Int:
    """Post-IK-detection anatomical DOF calibration pass (#052):
    1. For every `FRIG_IK_ROLE_LEG` and `FRIG_IK_ROLE_ARM` chain in `rig.ik_chains`, computes
       the anatomical bend axis from `(root, mid, end)` + `pole_local` in the hinge joint's
       rest local frame and emits strict 1-DOF `FrigJointDef.set_hinge_limits` (`HJNT`) on knees
       and elbows so `FullBodyIkSolver` prevents hyperextension and off-axis twist.
    2. Runs `detect_humanoid_roles` to apply tighter anatomical swing/twist cone limits on
       spine, chest, neck, and intermediate thoracic/lumbar spine joints.
    Returns the total number of joints calibrated."""
    var nj = len(rig.joints)
    if nj < 3:
        return 0

    # Topological order for RetargetSkeleton (parents precede children)
    var done = List[Bool](length=nj, fill=False)
    var order = List[Int](capacity=nj)
    var orig_to_rsk = List[Int](length=nj, fill=-1)
    for _ in range(nj):
        var progressed = False
        for i in range(nj):
            if done[i]:
                continue
            var p = rig.joints[i].parent_index
            if p < 0 or p >= nj or done[p]:
                orig_to_rsk[i] = len(order)
                order.append(i)
                done[i] = True
                progressed = True
        if not progressed:
            break
    if len(order) < 3:
        return 0

    var rsk = RetargetSkeleton()
    for k in range(len(order)):
        var oi = order[k]
        ref jd = rig.joints[oi]
        var rp = orig_to_rsk[jd.parent_index] if (jd.parent_index >= 0 and jd.parent_index < nj) else -1
        _ = rsk.add(jd.name, rp, jd.translation, jd.rotation)

    var world_p = List[Vec3]()
    var world_r = List[Quat]()
    rsk.rest_world(world_p, world_r)

    var hmap = detect_humanoid_roles(rsk)
    var hips_o_pre = order[hmap.joint[R_HIPS]] if hmap.joint[R_HIPS] >= 0 else -1
    var spine_o_pre = order[hmap.joint[R_SPINE]] if hmap.joint[R_SPINE] >= 0 else -1
    var chest_o_pre = order[hmap.joint[R_CHEST]] if hmap.joint[R_CHEST] >= 0 else -1
    var l_ul_o = order[hmap.joint[R_L_UPPER_LEG]] if hmap.joint[R_L_UPPER_LEG] >= 0 else -1
    var r_ul_o = order[hmap.joint[R_R_UPPER_LEG]] if hmap.joint[R_R_UPPER_LEG] >= 0 else -1
    var l_ll_o = order[hmap.joint[R_L_LOWER_LEG]] if hmap.joint[R_L_LOWER_LEG] >= 0 else -1
    var r_ll_o = order[hmap.joint[R_R_LOWER_LEG]] if hmap.joint[R_R_LOWER_LEG] >= 0 else -1

    var child_count = List[Int](length=nj, fill=0)
    for ji in range(nj):
        var p = rig.joints[ji].parent_index
        if p >= 0 and p < nj:
            child_count[p] += 1

    var calibrated = 0

    # 1. Calibrate anatomical 1-DOF `HJNT` hinge limits on knees & elbows from `rig.ik_chains`
    for ci in range(len(rig.ik_chains)):
        var role = rig.ik_chains[ci].role
        if role != FRIG_IK_ROLE_LEG and role != FRIG_IK_ROLE_ARM:
            continue
        var r_idx = _find_rig_joint_idx(rig, rig.ik_chains[ci].root_joint)
        var m_idx = _find_rig_joint_idx(rig, rig.ik_chains[ci].mid_joint)
        var e_idx = _find_rig_joint_idx(rig, rig.ik_chains[ci].end_joint)
        if r_idx < 0 or m_idx < 0 or e_idx < 0:
            continue
        var rr = orig_to_rsk[r_idx]
        var rm = orig_to_rsk[m_idx]
        var re = orig_to_rsk[e_idx]
        if rr < 0 or rm < 0 or re < 0:
            continue

        var hinge_j = m_idx
        var v_up = world_p[rm] - world_p[rr]
        var v_lo = world_p[re] - world_p[rm]

        # Footless/handless 2-bone chain (`trunk/pelvis/chest -> hip/shoulder (m_idx) -> knee/elbow (e_idx)`
        # with zero child joints on `e_idx`, including quadruped legs, footless humanoid legs, and 2-bone
        # `reeb_limb_*` chains): place the `HJNT` hinge on `e_idx` and keep anatomical swing-twist cone
        # limits on the proximal hip/shoulder ball-socket `m_idx` (#052).
        var is_footless_humanoid_leg = (
            role == FRIG_IK_ROLE_LEG
            and (m_idx == l_ul_o or m_idx == r_ul_o)
            and (e_idx == l_ll_o or e_idx == r_ll_o)
        )
        var r_is_trunk = (
            rig.joints[r_idx].parent_index < 0
            or child_count[r_idx] >= 2
            or (
                not _is_reeb_limb_name(rig.joints[r_idx].name)
                and _is_reeb_limb_name(rig.joints[m_idx].name)
            )
        )
        if is_footless_humanoid_leg or (child_count[e_idx] == 0 and r_is_trunk):
            hinge_j = e_idx
            if rig.joints[m_idx].parent_index >= 0 and not rig.joints[m_idx].has_dof_limits:
                var tw_m = _local_bone_axis_for_joint(rig, m_idx, orig_to_rsk, world_p, world_r)
                rig.joints[m_idx].set_dof_limits(
                    Float32(1.35), Float32(1.35), Float32(-0.75), Float32(0.75), tw_m
                )
                calibrated += 1
            v_up = world_p[re] - world_p[rm]
            var q_e_w = world_r[re].normalized()
            var tw_e = rig.joints[e_idx].twist_axis
            if rig.joints[e_idx].has_dof_limits and tw_e.length_squared() > Float32(1.0e-8):
                v_lo = q_e_w.rotate(tw_e.normalized())
            else:
                v_lo = v_up

        if v_up.length_squared() < Float32(1.0e-8) or v_lo.length_squared() < Float32(1.0e-8):
            continue
        var u_up = v_up.normalized()
        var u_lo = v_lo.normalized()

        var pole = rig.ik_chains[ci].pole_local
        if pole.length_squared() < Float32(1.0e-8):
            pole = Vec3(Float32(0.0), Float32(0.0), Float32(1.0)) if role == FRIG_IK_ROLE_LEG else Vec3(Float32(0.0), Float32(0.0), Float32(-1.0))
        else:
            pole = pole.normalized()

        # By BAC-CAB: `(pole_perp x u_lo) x u_lo = -pole_perp`, so positive flexion (+theta)
        # around `axis_model` bends the mid joint toward `+pole` and swings `u_lo` toward `-pole`.
        var pole_perp = pole - u_lo * pole.dot(u_lo)
        var axis_model: Vec3
        if pole_perp.length_squared() > Float32(1.0e-6):
            axis_model = pole_perp.cross(u_lo).normalized()
        else:
            var nat = u_up.cross(u_lo)
            if nat.length_squared() > Float32(1.0e-6):
                axis_model = nat.normalized()
                if axis_model.cross(u_lo).dot(pole) > Float32(0.0):
                    axis_model = axis_model * Float32(-1.0)
            else:
                var alt = Vec3(Float32(1.0), Float32(0.0), Float32(0.0)) if abs(u_lo.x) < Float32(0.9) else Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
                axis_model = alt.cross(u_lo).normalized()

        var rh = orig_to_rsk[hinge_j]
        var q_h_world = world_r[rh].normalized()
        var q_h_inv = q_h_world.conjugate()
        var hax_local = q_h_inv.rotate(axis_model).normalized()
        var bone_ax_local = q_h_inv.rotate(u_lo).normalized()

        # Account for slight rest-pose pre-bend while strictly prohibiting hyperextension past straight.
        var sin_pre = u_up.cross(u_lo).dot(axis_model)
        var cos_pre = max(Float32(-1.0), min(Float32(1.0), u_up.dot(u_lo)))
        var pre_bend = det_atan2(sin_pre, cos_pre)
        var h_min = -max(Float32(0.0), min(Float32(0.18), pre_bend))
        var h_max = Float32(2.443461) if role == FRIG_IK_ROLE_LEG else Float32(2.530727)

        rig.joints[hinge_j].set_hinge_limits(
            hax_local,
            h_min,
            h_max,
            hinge_off_axis_rad=Float32(0.0),
            hinge_allow_twist=False,
            twist_axis=bone_ax_local,
            twist_min_rad=Float32(0.0),
            twist_max_rad=Float32(0.0),
        )
        calibrated += 1

    # 2. Apply tighter anatomical swing-twist cones to spine, chest, and neck joints
    var hips_branches = child_count[hips_o_pre] if hips_o_pre >= 0 else 0
    if hmap.mapped() >= 3 or (hmap.mapped() >= 2 and hips_branches >= 2):
        var hips_o = hips_o_pre
        var spine_o = spine_o_pre
        var chest_o = chest_o_pre
        var neck_o = order[hmap.joint[R_NECK]] if hmap.joint[R_NECK] >= 0 else -1
        var head_o = order[hmap.joint[R_HEAD]] if hmap.joint[R_HEAD] >= 0 else -1

        if spine_o >= 0 and rig.joints[spine_o].parent_index >= 0 and not rig.joints[spine_o].is_hinge:
            var tw = _local_bone_axis_for_joint(rig, spine_o, orig_to_rsk, world_p, world_r)
            rig.joints[spine_o].set_dof_limits(
                Float32(0.523599), Float32(0.436332), Float32(-0.436332), Float32(0.436332), tw
            )
            calibrated += 1
        if chest_o >= 0 and chest_o != spine_o and rig.joints[chest_o].parent_index >= 0 and not rig.joints[chest_o].is_hinge:
            var tw = _local_bone_axis_for_joint(rig, chest_o, orig_to_rsk, world_p, world_r)
            rig.joints[chest_o].set_dof_limits(
                Float32(0.436332), Float32(0.383972), Float32(-0.436332), Float32(0.436332), tw
            )
            calibrated += 1
        if neck_o >= 0 and neck_o != chest_o and neck_o != spine_o and rig.joints[neck_o].parent_index >= 0 and not rig.joints[neck_o].is_hinge:
            var tw = _local_bone_axis_for_joint(rig, neck_o, orig_to_rsk, world_p, world_r)
            rig.joints[neck_o].set_dof_limits(
                Float32(0.610865), Float32(0.523599), Float32(-0.698132), Float32(0.698132), tw
            )
            calibrated += 1

        # Also tighten any intermediate spine vertebrae between `head`/`neck`/`chest` and `hips`
        var walk_start = head_o if head_o >= 0 else (neck_o if neck_o >= 0 else chest_o)
        if walk_start >= 0 and hips_o >= 0:
            var cur = rig.joints[walk_start].parent_index
            var iteration_guard = 0
            while cur >= 0 and cur < nj and cur != hips_o and iteration_guard < nj:
                if cur != spine_o and cur != chest_o and cur != neck_o and not rig.joints[cur].is_hinge and rig.joints[cur].parent_index >= 0:
                    var tw = _local_bone_axis_for_joint(rig, cur, orig_to_rsk, world_p, world_r)
                    rig.joints[cur].set_dof_limits(
                        Float32(0.471239), Float32(0.401426), Float32(-0.436332), Float32(0.436332), tw
                    )
                    calibrated += 1
                cur = rig.joints[cur].parent_index
                iteration_guard += 1

    return calibrated


def _has_reeb_joints(rig: FrigRigDef) -> Bool:
    for i in range(len(rig.joints)):
        if _is_reeb_limb_name(rig.joints[i].name) or _starts_with(rig.joints[i].name, "reeb_"):
            return True
    return False


def _compile_flrig_from_state(
    name: String,
    bones: List[RigBoneSegment],
    mut rig: FrigRigDef,
    constraints: List[RigConstraint],
    res: RigPipeResult,
):
    if len(rig.joints) == 0:
        var use_bones = bones.copy() if len(bones) > 0 else _bones_from_res_joints(res)
        for bi in range(len(use_bones)):
            ref bn = use_bones[bi]
            var par_pos = use_bones[bn.parent].head if (bn.parent >= 0 and bn.parent < len(use_bones)) else Vec3()
            var axis_local = (bn.tail - bn.head).normalized()
            if axis_local.length_squared() < Float32(1.0e-6):
                axis_local = Vec3(0.0, 1.0, 0.0)
            var jd = FrigJointDef(bn.name, bn.parent, bn.head - par_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
            if bn.parent >= 0:
                jd.set_dof_limits(Float32(1.35), Float32(1.35), Float32(-0.75), Float32(0.75), axis_local)
            rig.joints.append(jd^)
    if name.byte_length() > 0:
        rig.name = name
    elif rig.name.byte_length() == 0:
        rig.name = "compiled_rig"
    rig.constraints.clear()
    for ci in range(len(constraints)):
        ref c = constraints[ci]
        rig.constraints.append(
            FrigConstraintDef(
                c.kind, c.node_a, c.node_b, c.target_value, c.min_limit, c.max_limit, c.stiffness
            )
        )
    _auto_generate_reeb_ik_chains(rig)
    if not _has_reeb_joints(rig):
        _ = auto_generate_humanoid_ik_chains(rig)
    _ = calibrate_anatomical_dof_limits(rig)
    rig.compute_inverse_bind_matrices()


@always_inline
def _ur_zup_to_yup(x: Float32, y: Float32, z: Float32) -> Vec3:
    """Inverse of `unirig_rig._yup_to_zup` `(x, -z, y)` -> glTF/Flint Y-up `(x, z, -y)`."""
    return Vec3(x, z, -y)


def ur_skeleton_to_bones(skel: UrSkeleton, convert_zup_to_yup: Bool = True) -> List[RigBoneSegment]:
    """Converts a UniRig `UrSkeleton` (Z-up by default) into Y-up geodesic-binding `RigBoneSegment`s."""
    var nb = skel.num_bones()
    var out = List[RigBoneSegment](capacity=nb)
    for i in range(nb):
        var h = (
            _ur_zup_to_yup(skel.joints[i].x, skel.joints[i].y, skel.joints[i].z)
            if convert_zup_to_yup
            else Vec3(skel.joints[i].x, skel.joints[i].y, skel.joints[i].z)
        )
        var t = (
            (
                _ur_zup_to_yup(skel.tails[i].x, skel.tails[i].y, skel.tails[i].z)
                if convert_zup_to_yup
                else Vec3(skel.tails[i].x, skel.tails[i].y, skel.tails[i].z)
            )
            if i < len(skel.tails)
            else h + Vec3(Float32(0.0), Float32(0.05), Float32(0.0))
        )
        var par = skel.parents[i] if i < len(skel.parents) else -1
        var bname = skel.names[i] if (i < len(skel.names) and skel.names[i].byte_length() > 0) else ("bone_" + String(i))
        var blen = max(Float32(0.02), (t - h).length())
        out.append(RigBoneSegment(bname, par, h, t, max(Float32(0.02), blen * Float32(0.25))))
    return out^


def ur_skeleton_to_flrig(
    skel: UrSkeleton, name: String = "unirig", convert_zup_to_yup: Bool = True
) -> FrigRigDef:
    """Exports a UniRig `UrSkeleton` directly into a Y-up compiled `.flrig` v2 `FrigRigDef`
    with local translations, swing-twist DOF limits, and precomputed inverse-bind matrices."""
    var rig = FrigRigDef(name if name.byte_length() > 0 else "unirig")
    var nb = skel.num_bones()
    for i in range(nb):
        var h = (
            _ur_zup_to_yup(skel.joints[i].x, skel.joints[i].y, skel.joints[i].z)
            if convert_zup_to_yup
            else Vec3(skel.joints[i].x, skel.joints[i].y, skel.joints[i].z)
        )
        var t = (
            (
                _ur_zup_to_yup(skel.tails[i].x, skel.tails[i].y, skel.tails[i].z)
                if convert_zup_to_yup
                else Vec3(skel.tails[i].x, skel.tails[i].y, skel.tails[i].z)
            )
            if i < len(skel.tails)
            else h + Vec3(Float32(0.0), Float32(0.05), Float32(0.0))
        )
        var par = skel.parents[i] if i < len(skel.parents) else -1
        var par_pos = (
            (
                _ur_zup_to_yup(skel.joints[par].x, skel.joints[par].y, skel.joints[par].z)
                if convert_zup_to_yup
                else Vec3(skel.joints[par].x, skel.joints[par].y, skel.joints[par].z)
            )
            if (par >= 0 and par < nb)
            else Vec3()
        )
        var bname = skel.names[i] if (i < len(skel.names) and skel.names[i].byte_length() > 0) else ("bone_" + String(i))
        var axis_local = (t - h).normalized()
        if axis_local.length_squared() < Float32(1.0e-6):
            axis_local = Vec3(0.0, 1.0, 0.0)
        var jd = FrigJointDef(bname, par, h - par_pos, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        if par >= 0:
            jd.set_dof_limits(Float32(1.35), Float32(1.35), Float32(-0.75), Float32(0.75), axis_local)
        rig.joints.append(jd^)
    _ = auto_generate_humanoid_ik_chains(rig)
    _ = calibrate_anatomical_dof_limits(rig)
    rig.compute_inverse_bind_matrices()
    return rig^


def _non_reeb_joint_count(rig: FrigRigDef) -> Int:
    var cnt = 0
    for i in range(len(rig.joints)):
        if not (_is_reeb_limb_name(rig.joints[i].name) or _starts_with(rig.joints[i].name, "reeb_")):
            cnt += 1
    return cnt


def extract_rig_pipe_from_native_model(
    mut mdl: NativeModel,
    name: String,
    mut bones: List[RigBoneSegment],
    mut rig: FrigRigDef,
    mut res: RigPipeResult,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> Bool:
    """Extracts unified Y-up skeleton bones across ALL `mdl.skins[0..N-1]`, `.flrig` v2
    `FrigRigDef` (preserving per-joint authored `inverse_bind` matrices & emitting Reeb/humanoid
    IK chains), and remapped bound mesh with CoR pivots from any skinned `NativeModel`
    (glTF, UniRig, or Make-It-Animatable)."""
    if len(mdl.meshes) == 0 or len(mdl.skins) == 0:
        return False
    var skin_map = _build_unified_skin(mdl)
    var nj = len(skin_map.unified_joints)
    if nj == 0:
        return False

    var bound_m = _merge_world_baked_meshes(mdl)
    var cor_pool_addr = Int(pool_opt.value()) if pool_opt else 0
    if len(bound_m.centers) != bound_m.vertex_count() * 3 and bound_m.vertex_count() > 0:
        bound_m.centers = _compute_mesh_cor(bound_m, pool_address=cor_pool_addr)
    res.bound_vertices = bound_m.vertex_count()
    res.cor_computed = len(bound_m.centers) == res.bound_vertices * 3
    res.bound_mesh = bound_m^
    res.has_bound_mesh = True

    var wxf = mdl.global_transforms()
    ref sk_joints = skin_map.unified_joints

    var n_nodes = len(mdl.nodes)
    var node_parent = List[Int](length=n_nodes, fill=-1)
    for ni in range(n_nodes):
        for ci in range(len(mdl.nodes[ni].children)):
            var ch = mdl.nodes[ni].children[ci]
            if ch >= 0 and ch < n_nodes:
                node_parent[ch] = ni
    var node_to_joint = List[Int](length=n_nodes, fill=-1)
    for ji in range(nj):
        var nid = sk_joints[ji]
        if nid >= 0 and nid < n_nodes:
            node_to_joint[nid] = ji

    var j_world = List[Vec3](capacity=nj)
    var j_par = List[Int](capacity=nj)
    var j_direct_par = List[Bool](capacity=nj)
    for ji in range(nj):
        var nid = sk_joints[ji]
        var wp = (
            Vec3(wxf[nid].values[12], wxf[nid].values[13], wxf[nid].values[14])
            if (nid >= 0 and nid < len(wxf))
            else Vec3()
        )
        j_world.append(wp)
        var imm_p = node_parent[nid] if (nid >= 0 and nid < n_nodes) else -1
        var pn = imm_p
        var iteration_guard = 0
        while pn >= 0 and pn < n_nodes and node_to_joint[pn] < 0 and iteration_guard < n_nodes:
            pn = node_parent[pn]
            iteration_guard += 1
        var pj = node_to_joint[pn] if (pn >= 0 and pn < n_nodes) else -1
        j_par.append(pj)
        j_direct_par.append(pj >= 0 and pn == imm_p)

    bones.clear()
    var rig_name = (
        name
        if name.byte_length() > 0
        else (skin_map.primary_name if skin_map.primary_name.byte_length() > 0 else String("unirig"))
    )
    rig = FrigRigDef(rig_name)
    res.joints.clear()
    res.edges_a.clear()
    res.edges_b.clear()
    for ji in range(nj):
        var nid = sk_joints[ji]
        var par = j_par[ji]
        var jname = (
            mdl.nodes[nid].name
            if (nid >= 0 and nid < n_nodes and mdl.nodes[nid].name.byte_length() > 0)
            else ("bone_" + String(ji))
        )
        var lt = mdl.nodes[nid].translation if (nid >= 0 and nid < n_nodes) else Vec3()
        var lr = mdl.nodes[nid].rotation if (nid >= 0 and nid < n_nodes) else Quat.identity()
        var ls = mdl.nodes[nid].scale if (nid >= 0 and nid < n_nodes) else Vec3(1.0, 1.0, 1.0)
        if par >= 0 and not j_direct_par[ji]:
            lt = j_world[ji] - j_world[par]
        var tail_p = j_world[ji] + Vec3(0.0, 0.05, 0.0)
        for cj in range(nj):
            if j_par[cj] == ji:
                tail_p = j_world[cj]
                break
        var blen = max(Float32(0.02), (tail_p - j_world[ji]).length())
        bones.append(RigBoneSegment(jname, par, j_world[ji], tail_p, max(Float32(0.02), blen * Float32(0.25))))
        var axis_local = (tail_p - j_world[ji]).normalized()
        if axis_local.length_squared() < Float32(1.0e-6):
            axis_local = Vec3(0.0, 1.0, 0.0)
        var jd = FrigJointDef(jname, par, lt, lr, ls)
        if par >= 0:
            jd.set_dof_limits(Float32(1.35), Float32(1.35), Float32(-0.75), Float32(0.75), axis_local)
        rig.joints.append(jd^)
        res.joints.append(j_world[ji])
        if par >= 0 and par < nj:
            res.edges_a.append(par)
            res.edges_b.append(ji)
    _auto_generate_reeb_ik_chains(rig)
    if (not _has_reeb_joints(rig)) or _non_reeb_joint_count(rig) >= 5:
        _ = auto_generate_humanoid_ik_chains(rig)
    _ = calibrate_anatomical_dof_limits(rig)
    rig.compute_inverse_bind_matrices()
    # Preserve authored GLB/MIA/UniRig inverse-bind matrices across ALL skins `0..N-1`
    for ji in range(nj):
        if skin_map.unified_has_ibm[ji]:
            rig.joints[ji].inverse_bind = skin_map.unified_ibms[ji].copy()
            rig.joints[ji].has_inverse_bind = True
    return True


def autorig_mesh_to_flrig(
    src_mesh: NativeMesh,
    template_kind: String = "humanoid",
    grid_resolution: Int = 32,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> RigPipeResult:
    """Fits a template skeleton to `src_mesh` bounds, binds via `bind_mesh_geodesic_voxel`
    (with 8-influence + CoR), and compiles a `.flrig` v2 binary, reusing `pool_opt` when provided (#052)."""
    var script = (
        "template " + template_kind
        + " | autorig " + template_kind + " " + String(max(12, min(128, grid_resolution)))
        + " | build_flrig " + template_kind
    )
    return eval_rig_pipe_with_mesh(script, src_mesh, pool_opt=pool_opt)


def bind_mesh_to_flrig(
    src_mesh: NativeMesh,
    template_kind: String = "humanoid",
    grid_resolution: Int = 32,
    falloff_power: Float32 = Float32(3.5),
    smooth_iterations: Int = 2,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> RigPipeResult:
    """Binds `src_mesh` to a template skeleton via `bind_geodesic` and compiles `.flrig` v2,
    reusing `pool_opt` when provided (#052)."""
    var script = (
        "template " + template_kind
        + " | bind_geodesic "
        + String(max(12, min(128, grid_resolution)))
        + " " + String(Float64(falloff_power))
        + " " + String(max(0, smooth_iterations))
        + " | build_flrig " + template_kind
    )
    return eval_rig_pipe_with_mesh(script, src_mesh, pool_opt=pool_opt)


def eval_rig_pipe(
    script: String,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> RigPipeResult:
    """Parses and executes a `|`-separated Rig-Pipe DSL expression, optionally reusing `pool_opt` (#052)."""
    return eval_rig_pipe_with_mesh(script, NativeMesh(), pool_opt=pool_opt)


def eval_rig_pipe_with_mesh(
    script: String,
    src_mesh: NativeMesh,
    pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = None,
) -> RigPipeResult:
    """End-to-end mesh-to-`.flrig` v2 Rig-Pipe DSL compiler and kinematic evaluator.
    When `pool_opt` points to a ready `JobPool`, reuses it across `autorig` / `bind_geodesic` /
    `fit_skeleton_to_mesh_interior` / CoR without spawning or stopping a temporary pool (#052)."""
    var res = RigPipeResult()
    var chain = IkChain()
    var active_mesh = src_mesh.copy()
    var bones = List[RigBoneSegment]()
    var rig = FrigRigDef()
    var constraints = List[RigConstraint]()
    var stages = _split_char(script, UInt8(124))  # '|'
    var has_ext_pool = False
    if pool_opt:
        if pool_opt.value()[].ready():
            has_ext_pool = True
    var local_pool = JobPool()
    var local_pool_started = False

    for si in range(len(stages)):
        var toks = _tokenize_ws(stages[si])
        if len(toks) == 0:
            continue
        var op = toks[0]
        res.ops_executed += 1

        if op == "chain":
            var n = max(1, min(12, _to_int(toks[1], 4) if len(toks) > 1 else 4))
            var seg_l = max(Float32(0.05), _to_f32(toks[2], Float32(0.4)) if len(toks) > 2 else Float32(0.4))
            chain = IkChain(Vec3(0.0, 0.0, 0.0))
            for i in range(n):
                var ax = Vec3(0.0, 0.0, 1.0) if (i & 1) == 0 else Vec3(0.0, 1.0, 0.0)
                chain.joints.append(IkJoint.make(ax, Vec3(seg_l, 0.0, 0.0), Float32(-140.0), Float32(140.0), Float32(10.0)))
            var fk = chain.forward_kinematics()
            res.joints = fk[0].copy()
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            bones = _bones_from_res_joints(res)
            rig = FrigRigDef()
            res.summary = "chain(" + String(n) + ")"

        elif op == "template":
            var kind = toks[1] if len(toks) > 1 else String("humanoid")
            _build_template_skeleton(kind, bones, rig, res)
            res.summary = "template(" + kind + ",joints=" + String(len(bones)) + ")"

        elif op == "mesh_biped":
            var lvl = BrushLevel()
            _ = lvl.add_box(Vec3(-0.30, 0.0, -0.10), Vec3(-0.06, 0.94, 0.10))   # Left leg
            _ = lvl.add_box(Vec3(0.06, 0.0, -0.10), Vec3(0.30, 0.94, 0.10))     # Right leg
            _ = lvl.add_box(Vec3(-0.30, 0.88, -0.12), Vec3(0.30, 1.48, 0.12))   # Torso
            _ = lvl.add_box(Vec3(-0.12, 1.46, -0.11), Vec3(0.12, 1.74, 0.11))   # Head
            _ = lvl.add_box(Vec3(-0.66, 1.28, -0.07), Vec3(-0.26, 1.46, 0.07))  # Left arm
            _ = lvl.add_box(Vec3(0.26, 1.28, -0.07), Vec3(0.66, 1.46, 0.07))    # Right arm
            active_mesh = lvl.build_mesh()
            res.summary = "mesh_biped(verts=" + String(active_mesh.vertex_count()) + ")"

        elif op == "load_glb":
            var glb_path = toks[1] if len(toks) > 1 else String("")
            var glb_bytes = read_bytes(glb_path) if glb_path.byte_length() > 0 else List[UInt8]()
            if len(glb_bytes) == 0:
                res.ok = False
                res.errors.append("load_glb_failed:" + glb_path)
            else:
                var mdl = parse_native_glb(glb_bytes)
                if len(mdl.meshes) == 0:
                    res.ok = False
                    res.errors.append("load_glb_no_meshes:" + glb_path)
                else:
                    var preserved_skin = False
                    var has_any_skin = False
                    var sk_name = String("glb_skin")
                    for sk_i in range(len(mdl.skins)):
                        if len(mdl.skins[sk_i].joints) > 0:
                            has_any_skin = True
                            if sk_name == "glb_skin" and mdl.skins[sk_i].name.byte_length() > 0:
                                sk_name = mdl.skins[sk_i].name
                    if has_any_skin:
                        var glb_pool_opt = pool_opt if has_ext_pool else Optional[Pointer[JobPool, MutAnyOrigin]](None)
                        if extract_rig_pipe_from_native_model(mdl, sk_name, bones, rig, res, pool_opt=glb_pool_opt):
                            if has_ext_pool:
                                res.reused_external_pool = True
                            active_mesh = res.bound_mesh.copy()
                            res.rig = rig.copy()
                            res.flrig_bytes = save_flrig_bytes(res.rig)
                            res.has_flrig = len(res.flrig_bytes) >= 16
                            preserved_skin = True
                            res.summary = (
                                "load_glb(meshes=" + String(len(mdl.meshes))
                                + ",verts=" + String(active_mesh.vertex_count())
                                + ",skin_joints=" + String(len(bones)) + ")"
                            )
                    if not preserved_skin:
                        active_mesh = _merge_world_baked_meshes(mdl)
                        res.summary = (
                            "load_glb(meshes=" + String(len(mdl.meshes))
                            + ",verts=" + String(active_mesh.vertex_count()) + ")"
                        )

        elif op == "autorig" or op == "auto_rig":
            var kind = toks[1] if len(toks) > 1 else String("humanoid")
            var grid_res = _to_int(toks[2], 32) if len(toks) > 2 else 32
            if len(toks) > 3 and _to_int(toks[2], -1) <= 0:
                grid_res = _to_int(toks[3], 32)
            if active_mesh.vertex_count() == 0:
                var lvl = BrushLevel()
                _ = lvl.add_box(Vec3(-0.30, 0.0, -0.10), Vec3(-0.06, 0.94, 0.10))
                _ = lvl.add_box(Vec3(0.06, 0.0, -0.10), Vec3(0.30, 0.94, 0.10))
                _ = lvl.add_box(Vec3(-0.30, 0.88, -0.12), Vec3(0.30, 1.48, 0.12))
                active_mesh = lvl.build_mesh()

            var eff_pool_addr: Int
            if has_ext_pool:
                eff_pool_addr = Int(pool_opt.value())
                res.reused_external_pool = True
            else:
                if not local_pool_started:
                    _ = local_pool.start(max(2, min(8, default_worker_count())))
                    local_pool_started = True
                eff_pool_addr = Int(Pointer(to=local_pool))
            var eff_pool_ptr = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=eff_pool_addr)
            var eff_pool_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = eff_pool_ptr

            var used_unirig_ml = False
            var used_mia_ml = False
            if kind == "unirig" and len(toks) > 2 and file_size(toks[2] + "/unirig_skel_encoder.onnx") > 0:
                grid_res = _to_int(toks[3], 32) if len(toks) > 3 else 32
                try:
                    var ur = UniRig.load(toks[2], gpu=False)
                    var src_mdl = NativeModel()
                    src_mdl.meshes.append(active_mesh.copy())
                    var src_nd = NativeNode()
                    src_nd.name = "unirig_src"
                    src_nd.mesh = 0
                    src_mdl.nodes.append(src_nd^)
                    src_mdl.roots.append(0)
                    # Route through `unirig_rig.rig_native_model` so `_yup_to_zup` / `_zup_to_yup`
                    # coordinate transforms and weight cleanup are always applied consistently (#052)
                    var ur_mdl = unirig_rig_native_model(
                        ur, src_mdl, UrGenConfig.greedy(), centers=True, cleanup=True
                    )
                    if extract_rig_pipe_from_native_model(ur_mdl, "unirig", bones, rig, res, pool_opt=eff_pool_opt):
                        res.autorig_mode = "unirig_onnx"
                        used_unirig_ml = True
                except:
                    used_unirig_ml = False
            elif kind == "mia" and len(toks) > 2 and file_size(toks[2] + "/mia_coarse.onnx") > 0:
                grid_res = _to_int(toks[3], 32) if len(toks) > 3 else 32
                try:
                    var mia = MakeItAnimatable.load(toks[2], gpu=False)
                    var src_mdl = NativeModel()
                    src_mdl.meshes.append(active_mesh.copy())
                    var src_nd = NativeNode()
                    src_nd.name = "mia_src"
                    src_nd.mesh = 0
                    src_mdl.nodes.append(src_nd^)
                    src_mdl.roots.append(0)
                    var mia_mdl = rig_native_model(
                        mia, src_mdl, rest=True, seed=0, centers=True, cleanup=True
                    )
                    if extract_rig_pipe_from_native_model(mia_mdl, "mia", bones, rig, res, pool_opt=eff_pool_opt):
                        res.autorig_mode = "mia_onnx"
                        used_mia_ml = True
                except:
                    used_mia_ml = False

            if not used_unirig_ml and not used_mia_ml:
                if kind == "medial" or kind == "auto" or kind == "unirig":
                    # Pure geometry-driven medial skeleton extracted directly from the mesh (#052)
                    bones = extract_medial_skeleton_from_mesh(active_mesh, num_segments=6, pool_opt=eff_pool_opt)
                    res.joints.clear()
                    res.edges_a.clear()
                    res.edges_b.clear()
                    for bi in range(len(bones)):
                        res.joints.append(bones[bi].head)
                        if bones[bi].parent >= 0:
                            res.edges_a.append(bones[bi].parent)
                            res.edges_b.append(bi)
                    rig = FrigRigDef()
                    res.interior_fitted_joints = len(bones) * 2
                    res.autorig_mode = "medial_geodesic"
                else:
                    var tpl_kind = String("humanoid") if (kind == "mia" or kind == "geodesic") else kind
                    _build_template_skeleton(tpl_kind, bones, rig, res)
                    # Fit template skeleton to active_mesh AABB, then refine joints to actual mesh interior via WindingBvh (#052)
                    var mvc = active_mesh.vertex_count()
                    if mvc > 0 and len(bones) > 0:
                        var mlo = Vec3(active_mesh.positions[0], active_mesh.positions[1], active_mesh.positions[2])
                        var mhi = mlo
                        for vi in range(1, mvc):
                            var vp = Vec3(active_mesh.positions[vi * 3], active_mesh.positions[vi * 3 + 1], active_mesh.positions[vi * 3 + 2])
                            mlo = Vec3(min(mlo.x, vp.x), min(mlo.y, vp.y), min(mlo.z, vp.z))
                            mhi = Vec3(max(mhi.x, vp.x), max(mhi.y, vp.y), max(mhi.z, vp.z))
                        var blo = bones[0].head
                        var bhi = bones[0].tail
                        for bi in range(len(bones)):
                            blo = Vec3(min(blo.x, min(bones[bi].head.x, bones[bi].tail.x)), min(blo.y, min(bones[bi].head.y, bones[bi].tail.y)), min(blo.z, min(bones[bi].head.z, bones[bi].tail.z)))
                            bhi = Vec3(max(bhi.x, max(bones[bi].head.x, bones[bi].tail.x)), max(bhi.y, max(bones[bi].head.y, bones[bi].tail.y)), max(bhi.z, max(bones[bi].head.z, bones[bi].tail.z)))
                        var b_h = max(Float32(1.0e-3), bhi.y - blo.y)
                        var m_h = max(Float32(1.0e-3), mhi.y - mlo.y)
                        var sc = m_h / b_h
                        var b_cx = (blo.x + bhi.x) * Float32(0.5)
                        var b_cz = (blo.z + bhi.z) * Float32(0.5)
                        var m_cx = (mlo.x + mhi.x) * Float32(0.5)
                        var m_cz = (mlo.z + mhi.z) * Float32(0.5)
                        for bi in range(len(bones)):
                            bones[bi].head = Vec3(m_cx + (bones[bi].head.x - b_cx) * sc, mlo.y + (bones[bi].head.y - blo.y) * sc, m_cz + (bones[bi].head.z - b_cz) * sc)
                            bones[bi].tail = Vec3(m_cx + (bones[bi].tail.x - b_cx) * sc, mlo.y + (bones[bi].tail.y - blo.y) * sc, m_cz + (bones[bi].tail.z - b_cz) * sc)
                            bones[bi].radius = max(Float32(0.015), bones[bi].radius * sc)
                        res.interior_fitted_joints = fit_skeleton_to_mesh_interior(active_mesh, bones, pool_opt=eff_pool_opt)
                        res.joints.clear()
                        for bi in range(len(bones)):
                            res.joints.append(bones[bi].head)
                        var saved_ik = rig.ik_chains.copy()
                        rig = FrigRigDef()
                        rig.ik_chains = saved_ik^
                    res.autorig_mode = "mia_fallback_geodesic" if kind == "mia" else "interior_geodesic"

                # When `kind == "unirig"` without ONNX weights, compute up to 8 influences directly
                # via UniRig `voxel_skin` and skip redundant `bind_mesh_geodesic_voxel_parallel` (#052).
                var used_voxel_skin = False
                if kind == "unirig" and len(bones) > 0 and active_mesh.vertex_count() > 0:
                    var j_flat = List[Float32](capacity=len(bones) * 3)
                    for bi in range(len(bones)):
                        var mid = (bones[bi].head + bones[bi].tail) * Float32(0.5)
                        j_flat.append(mid.x)
                        j_flat.append(mid.y)
                        j_flat.append(mid.z)
                    var vox_g = max(12, min(64, grid_res))
                    try:
                        var vskin_w = voxel_skin(eff_pool_ptr[], active_mesh.positions, active_mesh.indices, j_flat, g=vox_g)
                        if len(vskin_w) == active_mesh.vertex_count() * len(bones):
                            var j4 = List[UInt16]()
                            var w4 = List[Float32]()
                            var j_ex = List[UInt16]()
                            var w_ex = List[Float32]()
                            top_influences(vskin_w, len(bones), j4, w4, j_ex, w_ex)
                            var vmesh = active_mesh.copy()
                            vmesh.joints = j4^
                            vmesh.weights = w4^
                            vmesh.joints_extra = j_ex^
                            vmesh.weights_extra = w_ex^
                            vmesh.centers = _compute_mesh_cor(vmesh, pool_address=eff_pool_addr)
                            res.bound_vertices = vmesh.vertex_count()
                            res.cor_computed = len(vmesh.centers) == res.bound_vertices * 3
                            res.bound_mesh = vmesh^
                            res.has_bound_mesh = True
                            res.voxel_res_used = vox_g
                            res.sparse_voxel_mode = False
                            res.used_parallel_dijkstra = False
                            res.autorig_mode = "unirig_voxel_skin"
                            used_voxel_skin = True
                    except:
                        used_voxel_skin = False

                if not used_voxel_skin:
                    var bound = bind_mesh_geodesic_voxel_parallel(
                        eff_pool_ptr[],
                        active_mesh,
                        bones,
                        grid_resolution=grid_res,
                        falloff_power=Float32(3.5),
                        smooth_iterations=2,
                        compute_cor_pivots=True,
                    )
                    res.bound_mesh = bound.mesh.copy()
                    res.has_bound_mesh = True
                    res.bound_vertices = bound.bound_vertices
                    res.cor_computed = bound.cor_computed
                    res.voxel_res_used = bound.grid_resolution_used
                    res.sparse_voxel_mode = bound.sparse_mode
                    res.used_parallel_dijkstra = bound.used_parallel_dijkstra
                _compile_flrig_from_state(kind, bones, rig, constraints, res)
            res.rig = rig.copy()
            res.flrig_bytes = save_flrig_bytes(res.rig)
            res.has_flrig = len(res.flrig_bytes) >= 16
            res.summary = (
                "autorig(" + kind + ",mode=" + res.autorig_mode + ",joints=" + String(len(bones))
                + ",verts=" + String(res.bound_vertices) + ")"
            )

        elif op == "bind_geodesic":
            var grid_res = _to_int(toks[1], 32) if len(toks) > 1 else 32
            var falloff = _to_f32(toks[2], Float32(3.5)) if len(toks) > 2 else Float32(3.5)
            var smooth_it = _to_int(toks[3], 2) if len(toks) > 3 else 2
            if active_mesh.vertex_count() == 0:
                var lvl = BrushLevel()
                _ = lvl.add_box(Vec3(-0.30, 0.0, -0.10), Vec3(-0.06, 0.94, 0.10))
                _ = lvl.add_box(Vec3(0.06, 0.0, -0.10), Vec3(0.30, 0.94, 0.10))
                _ = lvl.add_box(Vec3(-0.30, 0.88, -0.12), Vec3(0.30, 1.48, 0.12))
                active_mesh = lvl.build_mesh()
            if len(bones) == 0:
                if len(res.joints) >= 2:
                    bones = _bones_from_res_joints(res)
                else:
                    _build_template_skeleton("humanoid", bones, rig, res)
            var eff_pool_addr: Int
            if has_ext_pool:
                eff_pool_addr = Int(pool_opt.value())
                res.reused_external_pool = True
            else:
                if not local_pool_started:
                    _ = local_pool.start(max(2, min(8, default_worker_count())))
                    local_pool_started = True
                eff_pool_addr = Int(Pointer(to=local_pool))
            var eff_pool_ptr = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=eff_pool_addr)
            var bound = bind_mesh_geodesic_voxel_parallel(
                eff_pool_ptr[],
                active_mesh,
                bones,
                grid_resolution=grid_res,
                falloff_power=falloff,
                smooth_iterations=smooth_it,
                compute_cor_pivots=True,
            )
            res.bound_mesh = bound.mesh.copy()
            res.has_bound_mesh = True
            res.bound_vertices = bound.bound_vertices
            res.cor_computed = bound.cor_computed
            res.voxel_res_used = bound.grid_resolution_used
            res.sparse_voxel_mode = bound.sparse_mode
            res.used_parallel_dijkstra = bound.used_parallel_dijkstra
            res.summary = (
                "bind_geodesic(res=" + String(bound.grid_resolution_used)
                + ",verts=" + String(bound.bound_vertices)
                + ",cor=" + String(bound.cor_computed) + ")"
            )

        elif op == "constrain":
            var kind_s = toks[1] if len(toks) > 1 else String("dist")
            var na = _to_int(toks[2], 0) if len(toks) > 2 else 0
            var nb_i = _to_int(toks[3], 1) if len(toks) > 3 else 1
            var val = _to_f32(toks[4], Float32(1.0)) if len(toks) > 4 else Float32(1.0)
            var mn = _to_f32(toks[5], Float32(-1.5)) if len(toks) > 5 else Float32(-1.5)
            var mx = _to_f32(toks[6], Float32(1.5)) if len(toks) > 6 else Float32(1.5)
            var ck = CONSTRAINT_DISTANCE
            if kind_s == "gear":
                ck = CONSTRAINT_GEAR_RATIO
            elif kind_s == "hinge":
                ck = CONSTRAINT_HINGE_LIMIT
            constraints.append(RigConstraint(ck, na, nb_i, val, mn, mx, Float32(1.0)))
            var nj = max(len(res.joints), max(na, nb_i) + 1)
            while len(res.joints) < nj:
                res.joints.append(Vec3(Float32(len(res.joints)) * Float32(0.4), 0.0, 0.0))
            var angs = List[Float32](length=nj, fill=Float32(0.0))
            var pins = List[Bool](length=nj, fill=False)
            pins[0] = True
            res.residual = solve_rig_constraints(res.joints, angs, pins, constraints, 16)
            res.constraints_solved = len(constraints)
            res.summary = "constrain(" + kind_s + ",n=" + String(len(constraints)) + ")"

        elif op == "build_flrig":
            var rname = toks[1] if len(toks) > 1 else String("")
            _compile_flrig_from_state(rname, bones, rig, constraints, res)
            res.rig = rig.copy()
            res.flrig_bytes = save_flrig_bytes(res.rig)
            res.has_flrig = len(res.flrig_bytes) >= 16
            res.summary = (
                "build_flrig(v2,joints=" + String(len(res.rig.joints))
                + ",bytes=" + String(len(res.flrig_bytes)) + ")"
            )

        elif op == "save_flrig":
            var out_path = toks[1] if len(toks) > 1 else String("out.flrig")
            if not res.has_flrig:
                _compile_flrig_from_state("", bones, rig, constraints, res)
                res.rig = rig.copy()
                res.flrig_bytes = save_flrig_bytes(res.rig)
                res.has_flrig = len(res.flrig_bytes) >= 16
            var wrote = save_flrig_file(out_path, res.rig)
            if not wrote:
                res.ok = False
                res.errors.append("save_flrig_failed:" + out_path)
            res.summary = "save_flrig(" + out_path + ")"

        elif op == "save_glb":
            var out_path = toks[1] if len(toks) > 1 else String("out.glb")
            var mdl = NativeModel()
            var mesh_to_save = res.bound_mesh.copy() if res.has_bound_mesh else active_mesh.copy()

            # Ensure compiled skeleton + exact inverse-bind matrices for NativeSkin emission (#052)
            var save_rig = res.rig.copy()
            if len(save_rig.joints) == 0 and (len(bones) > 0 or len(res.joints) >= 2):
                _compile_flrig_from_state("", bones, save_rig, constraints, res)
            elif len(save_rig.joints) > 0:
                var need_ibm = False
                for ji in range(len(save_rig.joints)):
                    if not save_rig.joints[ji].has_inverse_bind:
                        need_ibm = True
                        break
                if need_ibm:
                    save_rig.compute_inverse_bind_matrices()

            var n_j = len(save_rig.joints)
            for ji in range(n_j):
                ref jdef = save_rig.joints[ji]
                var nd = NativeNode()
                nd.name = jdef.name if jdef.name.byte_length() > 0 else ("Bone_" + String(ji))
                nd.translation = jdef.translation
                nd.rotation = jdef.rotation
                nd.scale = jdef.scale
                nd.base_translation = nd.translation
                nd.base_rotation = nd.rotation
                nd.base_scale = nd.scale
                mdl.nodes.append(nd^)
            for ji in range(n_j):
                var par = save_rig.joints[ji].parent_index
                if par >= 0 and par < n_j:
                    mdl.nodes[par].children.append(ji)
                else:
                    mdl.roots.append(ji)

            if n_j > 0:
                var skin = NativeSkin()
                skin.name = save_rig.name if save_rig.name.byte_length() > 0 else String("rig_pipe_skin")
                skin.joints = List[Int](capacity=n_j)
                skin.inverse_bind = List[Float32](capacity=n_j * 16)
                for ji in range(n_j):
                    skin.joints.append(ji)
                    ref ib = save_rig.joints[ji].inverse_bind
                    for c in range(16):
                        skin.inverse_bind.append(ib.values[c])
                mdl.skins.append(skin^)

            if mesh_to_save.vertex_count() > 0:
                if n_j > 0:
                    mesh_to_save.skin = 0
                mdl.max_influences = (
                    8
                    if mesh_to_save.has_extra_influences()
                    else (4 if len(mesh_to_save.joints) > 0 else 0)
                )
                mdl.meshes.append(mesh_to_save^)
                var mesh_nd = NativeNode()
                mesh_nd.name = "RigPipeMesh"
                mesh_nd.mesh = 0
                if n_j > 0:
                    mesh_nd.skin = 0
                mesh_nd.scale = Vec3(1.0, 1.0, 1.0)
                mesh_nd.base_scale = mesh_nd.scale
                var m_node_idx = len(mdl.nodes)
                mdl.nodes.append(mesh_nd^)
                mdl.roots.append(m_node_idx)

            var glb_bytes = encode_native_glb(mdl)
            if len(glb_bytes) < 12 or not write_file_durable(out_path, glb_bytes):
                res.ok = False
                res.errors.append("save_glb_failed:" + out_path)
            res.summary = "save_glb(" + out_path + ",bytes=" + String(len(glb_bytes)) + ")"

        elif op == "ik_sdls":
            var tx = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var ty = _to_f32(toks[2], Float32(0.6)) if len(toks) > 2 else Float32(0.6)
            var tz = _to_f32(toks[3], Float32(0.2)) if len(toks) > 3 else Float32(0.2)
            if len(chain.joints) == 0:
                for i in range(4):
                    var ax = Vec3(0.0, 0.0, 1.0) if (i & 1) == 0 else Vec3(0.0, 1.0, 0.0)
                    chain.joints.append(IkJoint.make(ax, Vec3(0.4, 0.0, 0.0)))
            var tgt = Vec3(tx, ty, tz)
            var sol = solve_ik_sdls(chain, tgt)
            var fk = chain.forward_kinematics()
            res.joints = fk[0].copy()
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            res.has_target = True
            res.target = tgt
            res.residual = sol.residual_m
            res.summary = "ik_sdls(res=" + String(Float64(sol.residual_m)) + ")"

        elif op == "ik_fabrik":
            var tx = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var ty = _to_f32(toks[2], Float32(0.6)) if len(toks) > 2 else Float32(0.6)
            var tz = _to_f32(toks[3], Float32(0.2)) if len(toks) > 3 else Float32(0.2)
            var cone = _to_f32(toks[4], Float32(75.0)) if len(toks) > 4 else Float32(75.0)
            if len(res.joints) < 2:
                res.joints.clear()
                for i in range(5):
                    res.joints.append(Vec3(Float32(i) * Float32(0.4), 0.0, 0.0))
            var tgt = Vec3(tx, ty, tz)
            var sol = solve_ik_fabrik(res.joints, tgt, max_cone_deg=cone)
            res.edges_a.clear(); res.edges_b.clear()
            for i in range(len(res.joints) - 1):
                res.edges_a.append(i); res.edges_b.append(i + 1)
            res.has_target = True
            res.target = tgt
            res.residual = sol.residual_m
            res.summary = "ik_fabrik(res=" + String(Float64(sol.residual_m)) + ")"

        elif op == "quadruped_gait":
            var gait = toks[1] if len(toks) > 1 else String("trot")
            var phase = _to_f32(toks[2], Float32(0.0)) if len(toks) > 2 else Float32(0.0)
            _build_quadruped_pose(gait, phase, res)
            res.summary = "quadruped_" + gait

        elif op == "gear":
            var ratio = _to_f32(toks[1], Float32(2.0)) if len(toks) > 1 else Float32(2.0)
            var deg = _to_f32(toks[2], Float32(45.0)) if len(toks) > 2 else Float32(45.0)
            var ta = deg * Float32(3.14159265 / 180.0)
            var tb = Float32(0.0)
            res.residual = xpbd_gear_couple(ta, tb, Float32(0.0), Float32(1.0), ratio)
            res.scalar_out = tb * Float32(180.0 / 3.14159265)
            res.summary = "gear(ratio=" + String(Float64(ratio)) + ")"

        elif op == "piston":
            var tgt = _to_f32(toks[1], Float32(0.8)) if len(toks) > 1 else Float32(0.8)
            var mn = _to_f32(toks[2], Float32(0.4)) if len(toks) > 2 else Float32(0.4)
            var mx = _to_f32(toks[3], Float32(1.2)) if len(toks) > 3 else Float32(1.2)
            var pa = Vec3(0.0, 0.0, 0.0)
            var pb = Vec3(0.3, 0.1, 0.0)
            res.residual = xpbd_piston_actuator(pa, pb, Float32(0.0), Float32(1.0), Vec3(1.0, 0.0, 0.0), tgt, mn, mx)
            res.scalar_out = (pb - pa).x
            res.joints.clear(); res.edges_a.clear(); res.edges_b.clear()
            res.joints.append(pa); res.joints.append(pb)
            res.edges_a.append(0); res.edges_b.append(1)
            res.summary = "piston(ext=" + String(Float64(res.scalar_out)) + ")"

        elif op == "tendon":
            var max_l = _to_f32(toks[1], Float32(1.4)) if len(toks) > 1 else Float32(1.4)
            var aa = Vec3(0.0, 0.0, 0.0)
            var ab = Vec3(1.5, 0.0, 0.0)
            var pulleys = List[Vec3]()
            pulleys.append(Vec3(0.5, 0.5, 0.0))
            pulleys.append(Vec3(1.0, 0.5, 0.0))
            res.residual = xpbd_spatial_tendon(aa, ab, Float32(0.0), Float32(1.0), pulleys, max_l)
            res.summary = "tendon(res=" + String(Float64(res.residual)) + ")"

        elif op == "inertialize":
            var x0 = _to_f32(toks[1], Float32(1.0)) if len(toks) > 1 else Float32(1.0)
            var v0 = _to_f32(toks[2], Float32(0.0)) if len(toks) > 2 else Float32(0.0)
            var dur = _to_f32(toks[3], Float32(0.4)) if len(toks) > 3 else Float32(0.4)
            var t_ev = _to_f32(toks[4], Float32(0.2)) if len(toks) > 4 else Float32(0.2)
            var iz = InertializeScalar()
            iz.start(x0, v0, dur)
            res.scalar_out = iz.evaluate_at(t_ev)
            res.summary = "inertialize(val=" + String(Float64(res.scalar_out)) + ")"

        elif op == "inertia":
            var shape = toks[1] if len(toks) > 1 else String("box")
            var w = _to_f32(toks[2], Float32(1.0)) if len(toks) > 2 else Float32(1.0)
            var h = _to_f32(toks[3], Float32(1.0)) if len(toks) > 3 else Float32(1.0)
            var d = _to_f32(toks[4], Float32(1.0)) if len(toks) > 4 else Float32(1.0)
            var rho = Float64(_to_f32(toks[5], Float32(1000.0))) if len(toks) > 5 else 1000.0
            var solid = brep_cylinder(w * Float32(0.5), h, 24) if shape == "cyl" else brep_box(w, h, d)
            var iner = compute_brep_inertia(solid, rho)
            res.mass_kg = iner.mass
            res.principal_inertia = iner.principal_moments
            res.summary = "inertia(mass=" + String(iner.mass) + ")"

        else:
            res.ok = False
            res.errors.append("unknown_op:" + op)

    if local_pool_started:
        local_pool.stop()
    return res^


# ---------------------------------------------------------------------------
# Zero-GPU 8-Frame Software Contact-Sheet PNG Renderer
# ---------------------------------------------------------------------------

def _put_px(mut pixels: List[UInt32], w: Int, h: Int, x: Int, y: Int, col: UInt32):
    if x >= 0 and x < w and y >= 0 and y < h:
        pixels[y * w + x] = col


def _draw_line(mut pixels: List[UInt32], w: Int, h: Int, x0_in: Int, y0_in: Int, x1: Int, y1: Int, col: UInt32):
    var x0 = x0_in
    var y0 = y0_in
    var dx = abs(x1 - x0)
    var sx = 1 if x0 < x1 else -1
    var dy = -abs(y1 - y0)
    var sy = 1 if y0 < y1 else -1
    var err = dx + dy
    for _ in range(dx - dy + 4):
        _put_px(pixels, w, h, x0, y0, col)
        _put_px(pixels, w, h, x0 + 1, y0, col)
        _put_px(pixels, w, h, x0, y0 + 1, col)
        if x0 == x1 and y0 == y1:
            break
        var e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _draw_disc(mut pixels: List[UInt32], w: Int, h: Int, cx: Int, cy: Int, r: Int, col: UInt32):
    var r2 = r * r
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r2:
                _put_px(pixels, w, h, cx + dx, cy + dy, col)


def render_rig_contact_sheet_png(
    mode: String = "quadruped_gallop",
    width: Int = 640,
    height: Int = 320,
) -> List[UInt8]:
    """Zero-GPU 4x2 (8-frame) orthographic skeleton + IK contact-sheet PNG renderer."""
    var w = max(128, width)
    var h = max(64, height)
    var bg = UInt32(0xFF161A20)
    var grid_c = UInt32(0xFF272E39)
    var bone_c = UInt32(0xFFE86A1F)
    var joint_c = UInt32(0xFFF2F0E8)
    var tgt_c = UInt32(0xFF28B5A8)
    var pixels = List[UInt32](length=w * h, fill=bg)

    var cw = w // 4
    var ch = h // 2

    # Cell borders
    for x in range(w):
        _put_px(pixels, w, h, x, ch, grid_c)
    for y in range(h):
        for col in range(1, 4):
            _put_px(pixels, w, h, col * cw, y, grid_c)

    for fi in range(8):
        var phase = Float32(fi) / Float32(8.0)
        var script: String
        if mode == "ik_sweep":
            var ang = phase * _TAU
            var tx = Float32(0.75) + Float32(0.35) * cos(ang)
            var ty = Float32(0.45) + Float32(0.35) * sin(ang)
            script = "chain 4 0.42 | ik_sdls " + String(Float64(tx)) + " " + String(Float64(ty)) + " 0.1"
        elif mode == "quadruped_trot":
            script = "quadruped_gait trot " + String(Float64(phase))
        else:
            script = "quadruped_gait gallop " + String(Float64(phase))

        var rr = eval_rig_pipe(script)
        var cx = (fi % 4) * cw + cw // 2
        var cy = (fi // 4) * ch + Int(Float32(ch) * Float32(0.72))
        var scale = Float32(min(cw, ch)) * Float32(0.34)

        # Ground line
        _draw_line(pixels, w, h, (fi % 4) * cw + 8, cy, (fi % 4 + 1) * cw - 8, cy, grid_c)

        # Draw bones
        for ei in range(len(rr.edges_a)):
            var a = rr.joints[rr.edges_a[ei]]
            var b = rr.joints[rr.edges_b[ei]]
            var ax = cx + Int((a.x + a.z * Float32(0.35)) * scale)
            var ay = cy - Int((a.y - a.z * Float32(0.18)) * scale)
            var bx = cx + Int((b.x + b.z * Float32(0.35)) * scale)
            var by = cy - Int((b.y - b.z * Float32(0.18)) * scale)
            _draw_line(pixels, w, h, ax, ay, bx, by, bone_c)

        # Draw joints
        for ji in range(len(rr.joints)):
            var p = rr.joints[ji]
            var px = cx + Int((p.x + p.z * Float32(0.35)) * scale)
            var py = cy - Int((p.y - p.z * Float32(0.18)) * scale)
            _draw_disc(pixels, w, h, px, py, 3, joint_c)

        # Draw IK target crosshair if present
        if rr.has_target:
            var tx = cx + Int((rr.target.x + rr.target.z * Float32(0.35)) * scale)
            var ty = cy - Int((rr.target.y - rr.target.z * Float32(0.18)) * scale)
            _draw_line(pixels, w, h, tx - 6, ty, tx + 6, ty, tgt_c)
            _draw_line(pixels, w, h, tx, ty - 6, tx, ty + 6, tgt_c)

    return encode_png(pixels, w, h, software="flint-rig-contact-sheet")
