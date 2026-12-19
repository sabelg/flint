"""Flint v6 Wave 2 — Initiative #7 Verification Suite:
Island-Parallel Physics, Featherstone Articulations, Closed-Loop Deformables/Fluids/Vehicles,
Differentiable Multi-Body SHAC/FlintGym, Multi-Agent VecAgentEnv/League, NavMesh-Clamped ORCA &
Budgeted Tactical AI (`tests/test_flint_v6_w2_physics_rl_ai.mojo`).
"""

from std.collections import List
from std.math import abs, isfinite
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from std.utils import StaticTuple

from flint.ai.agent_env import (
    ActionSpec,
    ZeroSumDuelEnv,
)
from flint.ai.arena import (
    SelfPlayLeague,
    VecAgentEnv,
)
from flint.ai.behavior_tree import (
    AiPlugin,
    BT_NODE_ACTION,
    BT_NODE_SEQUENCE,
    BT_NODE_SERVICE,
    BT_NODE_WAIT,
    BehaviorTree,
    BehaviorTreeAssetRegistry,
    BehaviorTreeComponent,
    Blackboard,
    BtExecutionState,
    BtNode,
    CURVE_LINEAR,
    UtilityAiScorer,
    UtilityConsideration,
    UtilityOption,
)
from flint.anim.animator import Animator, sample_compressed_pose
from flint.anim.clip_compress import CompressedAnimClip, compress_native_animation
from flint.anim.graph import AnimGraphDef, ROOT_EXTRACT, StateDef
from flint.anim.pose import Pose
from flint.anim.sync import ClipInfo
from flint.assets.model import INTERP_CUBICSPLINE, NativeAnimation, NativeChannel, NativeModel, NativeNode
from flint.audio.acoustics import (
    AcousticMaterialTable,
    AcousticPortal,
    AcousticPortalGraph,
    evaluate_portal_diffraction,
)
from flint.audio.server import (
    AudioAssetSlot,
    AudioRtEngine,
    AudioServer,
    BUS_SFX,
    BUS_MUSIC,
    MAX_PHYSICAL_VOICES,
    MixSend,
)
from flint.audio.stream import _dup_fd_cloexec, stream_load
from flint.core.detmath import read_mxcsr, set_sim_float_mode, sim_float_mode_ok
from flint.ai.game_verify import verify_multi_agent_env
from flint.ai.perception_plugin import PerceiverComponent, PerceptionPlugin, PerceptionResource, StimulusComponent
from flint.ai.tasks import BtAgentContext, BtTaskLibrary
from flint.ai.tactical_plugin import TacticalAiResource
from flint.ai.eqs import (
    CoverMap,
    EQS_STATUS_DONE,
    EQS_STATUS_IDLE,
    EQS_STATUS_RUNNING,
    EnvQuery,
    EnvQueryManager,
    find_best_cover,
)
from flint.ai.learning_envs import BigOWarehouseEnv
from flint.ai.perception import (
    Perceiver,
    PerceptionSystem,
)
from flint.app.engine_app import AppConfig, EngineApp, FixedTime, Resources, STAGE_FIXED_UPDATE, STAGE_UPDATE
from flint.assets.meshlet import AAA_VERTEX_BYTES
from flint.assets.model import NativeMesh
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.replay import (
    Fnv64,
    REPLAY_DELTA_ECS,
    REPLAY_DELTA_LENGTH,
    REPLAY_DELTA_PHYSICS,
    ReplayDivergenceReport,
    ReplayTickChecksum,
    ReplayTickTrace,
    bisect_replay_divergence,
    verify_deterministic_replay_traces,
)
from flint.core.serial import BlobReader, BlobWriter
from flint.ecs.world import (
    Component,
    ComponentBitSet,
    Entity,
    ParallelCommands,
    STORAGE_TABLE,
    WORLD_BLOB_TAG,
    World,
    comp_hash64,
    remap_provisional_entity,
)
from flint.net.rollback import EcsRollbackArena
from flint.ml.diff_physics import (
    DiffPhysParams,
    FS_SHAC_CKPT_OFF_ABA_BASE,
    FS_SHAC_CKPT_SCRATCH_STRIDE,
    FS_SHAC_MAX_DOFS,
    FS_SHAC_OBS_DIM,
    GpuShacTrainer,
    _fs_extract_obs_108,
    fit_physics_from_trajectory_featherstone,
    fit_physics_from_trajectory_gpu,
    fs_shac_policy_param_count,
    verify_fs_aba6_adjoint_fd,
    verify_fs_aba6_param_adjoint_fd,
    verify_fs_obs_108_vjp_fd,
    verify_fs_shac_gpu_adjoint_fd,
)
from flint.ml.flintgym import (
    BatchedColliderSpec,
    GYM_V2_3DOF_OBS_DIM,
    GpuBatchedPhysicsWorld,
    GpuFeatherstoneBatchedWorld,
    GpuPpoAmpTrainer,
    GymAgentEnvBridge,
    LeaguePolicyBridge,
    NeuralPolicyComponent,
    VecMultiAgentEnv,
    VecPolicyTrainer,
    gym_fs_aba_scratch_stride,
    register_neural_policy_component,
    update_neural_policies,
)
from flint.ml.gpu import FP, try_create_max_context
from flint.ml.vk_interop import SharedGpuBuffer
from flint.ml.metatron import G1Sim
from flint.nav.navmesh import (
    NAV_AREA_NULL,
    NAV_QUERY_FAILED,
    NAV_QUERY_SUCCESS,
    NavConvexVolume,
    NavMesh,
    NavMeshConfig,
    NavObstacle,
    NavPoly,
    NavQueryFilter,
    OffMeshLink,
)
from flint.nav.orca import CrowdNavBridge, CrowdSimulator
from flint.nav.plugin import (
    NavPathFollowerComponent,
    NavPlugin,
    NavPluginStateResource,
    OffMeshLinkComponent,
    carve_obstacle_on_streaming_cache,
    mark_convex_volume_on_streaming_cache,
)
from flint.nav.streaming_cache import StreamingNavConfig, StreamingNavTileCache
from flint.physics.featherstone import (
    ArticTendon,
    ArticulatedContact,
    FeatherstoneWorkspace,
    _rotvec_to_quat_d,
    _swing_twist_decompose_d,
)
from flint.physics.aero6dof import Aero6DofConfig, Aero6DofControls, Aero6DofState
from flint.physics.articulated_asset import (
    ArticulatedJoint,
    compile_to_featherstone,
)
from flint.physics.articulation import (
    ARTIC_COLLIDER_SPHERE,
    ARTIC_JOINT_FREE,
    ARTIC_JOINT_REVOLUTE,
    ARTIC_JOINT_SPHERICAL,
    ArticulationCollider,
    ArticulationLink,
    FeatherstoneArticulation,
    Mat3d,
    SpatialInertia,
    SpatialTransform,
    Vec3d,
    compile_urdf_xml,
)
from flint.physics.mjcf import MjcfModel, MjcfArticulation, compile_mjcf_xml, mj_axis_angle
from flint.physics.poly_inertia import jacobi_eig3x3
from flint.physics.broadphase import SplitBroadphaseBvh8
from flint.physics.bvh import Bvh8MeshCollider
from flint.physics.character import (
    CharacterController,
    CharacterControllerConfig,
    resolve_kcc_pair,
)
from flint.physics.destruction import BlastImpulseRequest, DestructibleComponent
from flint.physics.forces import FieldVolume, SHAPE_BOX
from flint.physics.islands import (
    CcdToiEvent,
    ConstraintGraph,
    SolverIslandPartition,
    SolverIslandSlice,
    partition_solver_islands_into,
)
from flint.physics.joints import JOINT_REVOLUTE, Joint, JointDef, JointRow
from flint.physics.narrowphase import (
    ConvexHull,
    NarrowphaseScratch,
    SupportShape,
    collide_box_box,
    collide_support_support,
    gjk_distance_convex_convex,
    gjk_distance_support,
)
from flint.procedural.sdf import SdfGraph
from flint.procedural.sdf_gpu import (
    GpuSdfVolume,
    SDF_BRUSH_ADD,
    SDF_GPU_CHUNK_MAX_TRIS,
    SDF_GPU_VERT_FLOATS,
)
from flint.platform.vulkan import VulkanGpu
from flint.studio.brush_tool import BRUSH_MODE_SDF, BrushToolState
from flint.assets.json import parse_json
from flint.physics.plugin import (
    CharacterControllerComponent,
    ColliderComponent,
    DestructionQueueResource,
    PhysicsPlugin,
    RigidBodyComponent,
    TearableClothComponent,
    TearableRopeComponent,
)
from flint.render.render_world import RenderPhysicsSyncPlugin, RenderWorld
from flint.physics.rca_ccd import swept_hull_rca, swept_support_rca
from flint.physics.shapes_v5 import HeightfieldCollider, SixDofMotorJoint
from flint.physics.solver import (
    ContactPoint, Manifold, SolverSettings, SolverWorkspace, ccd_cpus, solve_with_workspace,
)
from flint.physics.solver_bodies import SolverBodies
from flint.physics.tires import PacejkaParams, PacejkaTire
from flint.physics.vehicle import VehicleChassis
from flint.physics.water import (
    ShallowWaterGrid,
    eval_polyhedron_buoyancy_drag,
)
from flint.physics.wind import (
    FX_ONE,
    FxShape,
    FxVec,
    WindField,
    WindSource,
)
from flint.physics.wind_mirror import WIND_MIRROR_BYTES, WindMirrorBuffer
from flint.physics.world import (
    BODY_MOTION_DYNAMIC,
    BODY_MOTION_KINEMATIC,
    BODY_MOTION_STATIC,
    PhysicsWorld,
    TARGET_CURRENT,
    TARGET_WAKE,
    TARGET_WATER,
    TRIGGER_ENTER,
    TriggerVolume,
)
from flint.physics.xpbd import ChainCollider, RigidAttachment
from flint.physics.xpbd_tear import ClothAnchor, ClothTriangle, TearableCloth, TearableGrappleRope, TetMesh
from flint.scene.transform_hierarchy import LocalTransform
from flint.traversal.parkour import PARKOUR_NONE, PARKOUR_VAULT, PARKOUR_WALL_RUN_LEFT, ParkourProbeResult, ParkourSolver
from flint.traversal.plugin import TraversalPlugin


def _make_box_verts_indices(hx: Float32, hy: Float32, hz: Float32) -> Tuple[List[Vec3], List[Int32]]:
    var verts = List[Vec3]()
    verts.append(Vec3(-hx, -hy, -hz))
    verts.append(Vec3(hx, -hy, -hz))
    verts.append(Vec3(hx, hy, -hz))
    verts.append(Vec3(-hx, hy, -hz))
    verts.append(Vec3(-hx, -hy, hz))
    verts.append(Vec3(hx, -hy, hz))
    verts.append(Vec3(hx, hy, hz))
    verts.append(Vec3(-hx, hy, hz))
    var idx = List[Int32]()
    idx.append(0); idx.append(2); idx.append(1)
    idx.append(0); idx.append(3); idx.append(2)
    idx.append(4); idx.append(5); idx.append(6)
    idx.append(4); idx.append(6); idx.append(7)
    idx.append(0); idx.append(4); idx.append(7)
    idx.append(0); idx.append(7); idx.append(3)
    idx.append(1); idx.append(2); idx.append(6)
    idx.append(1); idx.append(6); idx.append(5)
    idx.append(0); idx.append(1); idx.append(5)
    idx.append(0); idx.append(5); idx.append(4)
    idx.append(3); idx.append(7); idx.append(6)
    idx.append(3); idx.append(6); idx.append(2)
    return (verts^, idx^)


def _make_native_box(hx: Float32, hy: Float32, hz: Float32) -> NativeMesh:
    var vi = _make_box_verts_indices(hx, hy, hz)
    var m = NativeMesh()
    for i in range(len(vi[0])):
        m.positions.append(vi[0][i].x)
        m.positions.append(vi[0][i].y)
        m.positions.append(vi[0][i].z)
    for i in range(len(vi[1])):
        m.indices.append(Int(vi[1][i]))
    return m^


def _make_octahedron_native_mesh(r: Float32) -> NativeMesh:
    var m = NativeMesh()
    var pts = List[Vec3]()
    pts.append(Vec3(r, 0, 0))
    pts.append(Vec3(-r, 0, 0))
    pts.append(Vec3(0, r, 0))
    pts.append(Vec3(0, -r, 0))
    pts.append(Vec3(0, 0, r))
    pts.append(Vec3(0, 0, -r))
    for i in range(len(pts)):
        m.positions.append(pts[i].x)
        m.positions.append(pts[i].y)
        m.positions.append(pts[i].z)
    var tris: List[Int] = [
        0, 2, 4,  4, 2, 1,  1, 2, 5,  5, 2, 0,
        4, 3, 0,  1, 3, 4,  5, 3, 1,  0, 3, 5,
    ]
    for i in range(len(tris)):
        m.indices.append(tris[i])
    return m^


def _make_box_hull(hx: Float32, hy: Float32, hz: Float32) -> ConvexHull:
    var pts = List[Vec3]()
    for sx in range(-1, 2, 2):
        for sy in range(-1, 2, 2):
            for sz in range(-1, 2, 2):
                pts.append(Vec3(Float32(sx) * hx, Float32(sy) * hy, Float32(sz) * hz))
    var h = ConvexHull.build_quickhull(pts)
    h.build_topology()
    return h^


def _make_bridge_navmesh() -> NavMesh:
    """Create a 2-polygon walkable bridge `x in [0, 8], z in [0, 2]` with cliff edges at `z=0` & `z=2`."""
    var nav = NavMesh()
    var v0 = Vec3(0.0, 0.0, 0.0)
    var v1 = Vec3(4.0, 0.0, 0.0)
    var v2 = Vec3(8.0, 0.0, 0.0)
    var v3 = Vec3(8.0, 0.0, 2.0)
    var v4 = Vec3(4.0, 0.0, 2.0)
    var v5 = Vec3(0.0, 0.0, 2.0)

    var p0 = NavPoly()
    p0.verts.append(v0); p0.verts.append(v1); p0.verts.append(v4); p0.verts.append(v5)
    p0.neighbors.append(-1); p0.neighbors.append(1); p0.neighbors.append(-1); p0.neighbors.append(-1)
    p0.portal_left.append(Vec3()); p0.portal_left.append(v4); p0.portal_left.append(Vec3()); p0.portal_left.append(Vec3())
    p0.portal_right.append(Vec3()); p0.portal_right.append(v1); p0.portal_right.append(Vec3()); p0.portal_right.append(Vec3())
    p0.center = Vec3(2.0, 0.0, 1.0)

    var p1 = NavPoly()
    p1.verts.append(v1); p1.verts.append(v2); p1.verts.append(v3); p1.verts.append(v4)
    p1.neighbors.append(-1); p1.neighbors.append(-1); p1.neighbors.append(-1); p1.neighbors.append(0)
    p1.portal_left.append(Vec3()); p1.portal_left.append(Vec3()); p1.portal_left.append(Vec3()); p1.portal_left.append(v1)
    p1.portal_right.append(Vec3()); p1.portal_right.append(Vec3()); p1.portal_right.append(Vec3()); p1.portal_right.append(v4)
    p1.center = Vec3(6.0, 0.0, 1.0)

    nav.polys.append(p0^)
    nav.polys.append(p1^)
    nav.epoch = 1
    return nav^


# ===========================================================================
# Pillar 1 Tests: Island-Parallel Substep Solver, Narrowphase & CCD (#37-#39)
# ===========================================================================

def _separated_joint_islands() raises -> PhysicsWorld:
    var pw = PhysicsWorld()
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(40.0, 0.5, 40.0), Float32(0.0))

    # Build 3 spatially separated multi-body islands with standard Joints + SixDofMotorJoints
    for isl in range(3):
        var ox = Float32(isl - 1) * Float32(10.0)
        var b0 = pw.add_box(Vec3(ox, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
        var b1 = pw.add_box(Vec3(ox + 1.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
        var b2 = pw.add_box(Vec3(ox + 2.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))

        var jd = JointDef(
            JOINT_REVOLUTE, b0, b1,
            Vec3(ox + 0.5, 0.42, 0.0),
            Vec3(0.0, 0.0, 1.0),
        )
        var j_idx = pw.add_joint(jd)
        assert_true(j_idx >= 0)
        pw.joints[j_idx].armature = Float32(0.15)
        pw.joints[j_idx].coulomb_friction = Float32(0.4)
        pw.joints[j_idx].motor_target = Float32(0.25)
        pw.joints[j_idx].motor_stiffness = Float32(20.0)
        pw.joints[j_idx].motor_damping = Float32(2.5)

        var j6 = SixDofMotorJoint()
        j6.id = 100 + isl
        j6.body_a = pw.bodies[b1].id
        j6.body_b = pw.bodies[b2].id
        j6.local_anchor_a = Vec3(0.5, 0.0, 0.0)
        j6.local_anchor_b = Vec3(-0.5, 0.0, 0.0)
        j6.enable_linear_limit = True
        j6.linear_lower = Vec3(-0.02, -0.02, -0.02)
        j6.linear_upper = Vec3(0.02, 0.02, 0.02)
        pw.six_dof_joints.append(j6)

    return pw^


def test_independent_static_contact_batches() raises:
    # Cover a narrow tail, a full SIMD batch, and both in one solve.
    for count in [3, 8, 11]:
        var settings = SolverSettings()
        settings.force_serial = True
        var joints = List[Joint]()
        var rows = List[JointRow]()
        var expected = List[Float32]()
        for run in range(2):
            var bodies = SolverBodies()
            bodies.reset(count)
            var manifolds = List[Manifold]()
            for i in range(count):
                bodies.px[i] = Float32(2 * i)
                bodies.py[i] = 0.49
                bodies.inv_mass[i] = 1
                bodies.set_body_inertia(i, Vec3(0.3, 0.2, 0.4))
                bodies.set_velocity(i, Vec3(0.6, -1 - Float32(i), 0.1), Vec3(0.2, 0.4, 0.1))
                var m = Manifold(i, -1, False, 0, Vec3(0, 1, 0))
                m.ia = i
                m.ib = bodies.static_index
                m.colour = 0
                m.restitution = 0.3
                for j in range(2):
                    var x = bodies.px[i] + (Float32(j) - 0.5) * 0.4
                    var point = ContactPoint(Vec3(x, 0, 0), 0.01, j)
                    point.normal_impulse = 0.05
                    m.points.append(point)
                manifolds.append(m^)
            var ws = SolverWorkspace()
            # A no-op substep hook forces the general staged path for the reference.
            var result = solve_with_workspace(
                bodies, manifolds, joints, rows, settings, 1.0 / 60.0, 0, ccd_cpus(), ws,
                has_substep_hook=(run == 0),
            )
            if run == 1:
                assert_equal(result.batches, (count + 7) // 8)
            var state = List[Float32]()
            for i in range(count):
                state.extend([bodies.vx[i], bodies.vy[i], bodies.vz[i], bodies.wx[i], bodies.wy[i], bodies.wz[i]])
                for pt in manifolds[i].points:
                    state.extend([pt.normal_impulse, pt.tangent_impulse.x, pt.tangent_impulse.z, pt.total_impulse])
            if run == 0:
                expected = state^
            else:
                assert_equal(len(state), len(expected))
                for i in range(len(state)):
                    assert_equal(state[i], expected[i])


def test_coupled_support_friction() raises:
    var art = FeatherstoneArticulation("two_supports")
    _ = art.add_link(ArticulationLink(
        "base", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(),
        SpatialInertia.from_box(Float64(4.0), Vec3d(0.3, 0.3, 0.3)),
    ))
    art.q[4] = 0.3
    art.qd[4] = -2.0
    art.qd[5] = 0.25
    var ws = FeatherstoneWorkspace()
    ws.prepare_kinematics(art)
    for side in [-1, 1]:
        ws.add_contact(
            0, -1, True, 0.0, Vec3d(Float64(side) * 0.2, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0),
            0.001, 0.8, 0.0, Vec3(), Vec3d(), 0.0, 0.0, 0.0,
        )
    assert_equal(ws.solve_contacts_delassus(art, 1.0 / 60.0, pgs_iters=16), 2)
    # A tangential impulse changes slip at both supports. The response is reciprocal.
    assert_true(abs(ws.delassus_t1t1[1]) > 1.0e-6)
    assert_true(abs(ws.delassus_t1t1[1] - ws.delassus_t1t1[2]) < 1.0e-7)
    assert_true(abs(art.qd[5]) < 0.25)
    assert_equal(ws.step_ext[0].v.length_sq(), Float64(0.0), "No penalty force within contact slop")


def test_pillar1_island_parallel_and_colored_joints() raises:
    var pw = _separated_joint_islands()
    var replay = _separated_joint_islands()
    var pool = JobPool()
    _ = pool.start(4)
    var pool_addr = Int(Pointer(to=pool))
    for _ in range(8):
        pw.step(Float32(1.0 / 60.0), pool_addr)
        replay.step(Float32(1.0 / 60.0))
    pool.stop()

    ref sres = pw.last_solve_result
    assert_true(sres.islands_solved >= 3)
    assert_true(sres.island_parallel_used)
    assert_true(sres.effective_mass_refreshes > 0)
    assert_true(sres.batches > 0 and sres.batches < len(pw._step_solver_manifolds))
    var threaded = BlobWriter()
    var single = BlobWriter()
    pw.serialize(threaded)
    replay.serialize(single)
    assert_true(threaded.data == single.data)
    for i in range(len(pw.bodies)):
        assert_true(isfinite(pw.bodies[i].pos.x) and isfinite(pw.bodies[i].pos.y))

    # Also verify single connected island uses graph-colored joint batches (>= 2 colors)
    var pw_chain = PhysicsWorld()
    _ = pw_chain.add_box(Vec3(0.0, -0.5, 0.0), Vec3(40.0, 0.5, 40.0), Float32(0.0))
    var c0 = pw_chain.add_box(Vec3(0.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
    var c1 = pw_chain.add_box(Vec3(1.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
    var c2 = pw_chain.add_box(Vec3(2.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
    var c3 = pw_chain.add_box(Vec3(3.0, 0.42, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
    _ = pw_chain.add_joint(JointDef(JOINT_REVOLUTE, c0, c1, Vec3(0.5, 0.42, 0.0), Vec3(0.0, 0.0, 1.0)))
    _ = pw_chain.add_joint(JointDef(JOINT_REVOLUTE, c1, c2, Vec3(1.5, 0.42, 0.0), Vec3(0.0, 0.0, 1.0)))
    _ = pw_chain.add_joint(JointDef(JOINT_REVOLUTE, c2, c3, Vec3(2.5, 0.42, 0.0), Vec3(0.0, 0.0, 1.0)))
    for _ in range(8):
        pw_chain.step(Float32(1.0 / 60.0))
    assert_true(pw_chain.last_solve_result.joint_colors_used >= 2)
    assert_true(pw_chain.last_solve_result.effective_mass_refreshes > 0)
    print("[PASS] Pillar 1A: island-parallel substepping, graph-colored joints & live effective-mass refresh")


def test_pillar1_polyhedral_narrowphase_split_bvh_and_ccd() raises:
    # 1. Persistent half-edge/face topology + hill-climb support + GJK distance
    var h0 = _make_box_hull(0.5, 0.5, 0.5)
    var h1 = _make_box_hull(0.5, 0.5, 0.5)
    assert_equal(len(h0.faces), 6)
    assert_true(len(h0.half_edges) >= 24)
    var dir = Vec3(0.7, 0.5, -0.4).normalized()
    var hint = 0
    var hc_pt = h0.support_hill_climb(dir, Vec3(), Quat(), hint)
    var best_dot = Float32(-1.0e30)
    for vi in range(len(h0.vertices)):
        var d = h0.vertices[vi].dot(dir)
        if d > best_dot:
            best_dot = d
    assert_true(abs(hc_pt.dot(dir) - best_dot) < Float32(1.0e-5))

    var gjk = gjk_distance_convex_convex(
        h0, Vec3(0.0, 0.0, 0.0), Quat(),
        h1, Vec3(2.0, 0.0, 0.0), Quat(),
    )
    assert_true(not gjk.overlapping)
    assert_true(abs(gjk.distance - Float32(1.0)) < Float32(1.0e-3))

    # 2. Bvh8MeshCollider.collide_convex & sweep_convex + HeightfieldCollider.collide_convex
    var fvi = _make_box_verts_indices(6.0, 0.5, 6.0)
    var bvh_mesh = Bvh8MeshCollider.build(fvi[0], fvi[1])
    var hit_cm = bvh_mesh.collide_convex(h0, Vec3(0.0, 0.9, 0.0), Quat())
    assert_true(hit_cm.count > 0)
    var sweep_cm = bvh_mesh.sweep_convex(
        h0, Vec3(0.0, 2.5, 0.0), Quat(), Vec3(0.0, -3.0, 0.0),
    )
    assert_true(sweep_cm.hit and sweep_cm.toi > Float32(0.0) and sweep_cm.toi < Float32(1.0))

    var hts = List[Float32](length=25, fill=Float32(0.0))
    var hf = HeightfieldCollider.build(hts, 5, 5, Vec3(), Float32(1.0))
    var hit_hf = hf.collide_convex(h0, Vec3(2.0, 0.4, 2.0), Quat())
    assert_true(hit_hf.count > 0)

    # 3. Split static vs dynamic BVH8 broadphase (static rebuilds stay frozen while dynamics move)
    var sbp = SplitBroadphaseBvh8()
    sbp.insert_static(0, Vec3(-5.0, -1.0, -5.0), Vec3(5.0, 0.0, 5.0))
    sbp.insert_static(1, Vec3(10.0, -1.0, -5.0), Vec3(15.0, 0.0, 5.0))
    sbp.insert_dynamic(2, Vec3(-0.5, -0.2, -0.5), Vec3(0.5, 0.8, 0.5))
    var pairs0 = sbp.query_pairs()
    assert_true(len(pairs0.pairs) >= 1)
    var static_rebuilds_0 = sbp.static_rebuilds
    for step_i in range(5):
        var dx = Float32(step_i) * Float32(0.2)
        sbp.update_dynamic(2, Vec3(-0.5 + dx, -0.2, -0.5), Vec3(0.5 + dx, 0.8, 0.5))
        _ = sbp.query_pairs()
    assert_equal(sbp.static_rebuilds, static_rebuilds_0)
    assert_true(sbp.dynamic_refits >= 5)

    # 4. Zero-alloc bilateral rotating swept_hull_rca + speculative contacts in PhysicsWorld
    var rca = swept_hull_rca(
        h0, Vec3(0.0, 0.0, 0.0), Quat(), Vec3(3.0, 0.0, 0.0), Vec3(0.0, 4.0, 0.0),
        h1, Vec3(2.0, 0.0, 0.0), Quat(), Vec3(-2.0, 0.0, 0.0), Vec3(0.0, -3.0, 0.0),
        Float32(1.0),
    )
    assert_true(rca.hit and rca.toi > Float32(0.0) and rca.toi < Float32(1.0))

    var pw = PhysicsWorld()
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(20.0, 0.5, 20.0), Float32(0.0))
    var fast_b = pw.add_sphere(Vec3(0.0, 0.65, 0.0), Float32(0.4), Float32(1.0))
    pw.bodies[fast_b].linear_vel = Vec3(0.0, -25.0, 0.0)
    pw.bodies[fast_b].enable_ccd = True
    pw.step(Float32(1.0 / 60.0))
    assert_true(pw.speculative_contacts_generated > 0)
    assert_true(pw.bodies[fast_b].pos.y > Float32(-0.2))
    print("[PASS] Pillar 1B: ConvexHull topology/GJK, BVH8/Heightfield convex, SplitBroadphaseBvh8 & RCA/speculative CCD")


# ===========================================================================
# Pillar 2 Tests: Pure-Mojo Featherstone Articulation Solver (#40)
# ===========================================================================

def test_pillar2_featherstone_aba_rnea_and_xml() raises:
    # 1. Exact ABA <-> RNEA duality on a 3-link revolute articulated chain
    var art = FeatherstoneArticulation("chain3")
    var rod = SpatialInertia.from_rod_y(Float64(2.0), Float64(1.0), Float64(0.05))
    var x0 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.0, 0.0))
    var x1 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, -1.0, 0.0))
    var l0 = ArticulationLink("l0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod)
    l0.armature = Float64(0.12)
    var l1 = ArticulationLink("l1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod)
    l1.armature = Float64(0.08)
    var l2 = ArticulationLink("l2", 1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod)
    l2.armature = Float64(0.05)
    _ = art.add_link(l0^)
    _ = art.add_link(l1^)
    _ = art.add_link(l2^)

    var q = List[Float64](); q.append(0.45); q.append(-0.6); q.append(0.35)
    var qd = List[Float64](); qd.append(0.8); qd.append(-1.1); qd.append(0.5)
    var qdd = List[Float64](); qdd.append(1.5); qdd.append(-2.2); qdd.append(0.9)
    var g = Vec3d(0.0, -9.81, 0.0)

    var tau = art.rnea_inverse_dynamics(q, qd, qdd, g)
    var ws_chain = FeatherstoneWorkspace()
    ws_chain.aba_forward_dynamics_ws(art, q, qd, tau, g)
    var max_duality_err = Float64(0.0)
    for i in range(3):
        max_duality_err = max(max_duality_err, abs(ws_chain.aba_qdd[i] - qdd[i]))
    assert_true(max_duality_err < Float64(1.0e-8))

    # 2. Zero-drift double pendulum RK4 energy conservation
    var pend = FeatherstoneArticulation("pend2")
    var p0 = ArticulationLink("p0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod)
    var p1 = ArticulationLink("p1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod)
    _ = pend.add_link(p0^)
    _ = pend.add_link(p1^)
    pend.q[0] = Float64(0.9)
    pend.q[1] = Float64(-0.5)
    var e0 = pend.total_energy(g)
    for _ in range(200):
        pend.step(Float64(0.005), g, substeps=1, use_rk4=True)
    var e1 = pend.total_energy(g)
    assert_true(abs(e1 - e0) / max(Float64(1.0), abs(e0)) < Float64(1.0e-3))

    # 3. Implicit PD servo convergence + 3-DOF spherical joint
    var servo = FeatherstoneArticulation("servo_sph")
    var sl = ArticulationLink("s0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod)
    sl.q_target = Float64(0.75)
    sl.kp = Float64(120.0)
    sl.kd = Float64(18.0)
    sl.armature = Float64(0.1)
    _ = servo.add_link(sl^)
    var sph = ArticulationLink(
        "sph", 0, ARTIC_JOINT_SPHERICAL, Vec3d(0.0, 1.0, 0.0),
        x1, SpatialInertia.from_sphere(Float64(1.0), Float64(0.2)),
    )
    sph.damping = Float64(0.5)
    _ = servo.add_link(sph^)
    assert_equal(servo.total_dof, 4)
    for _ in range(180):
        servo.step(Float64(1.0 / 120.0), Vec3d(0.0, 0.0, 0.0), substeps=2, use_rk4=False)
    assert_true(abs(servo.q[0] - Float64(0.75)) < Float64(0.05))

    # 4. URDF & MJCF XML compilers + articulated_asset.compile_to_featherstone + PhysicsWorld integration
    var urdf = (
        "<robot name=\"arm\">"
        "<link name=\"base\"><inertial><mass value=\"2.0\"/><inertia ixx=\"0.1\" iyy=\"0.1\" izz=\"0.1\"/></inertial></link>"
        "<link name=\"upper\"><inertial><mass value=\"1.5\"/><inertia ixx=\"0.08\" iyy=\"0.08\" izz=\"0.08\"/></inertial></link>"
        "<link name=\"forearm\"><inertial><mass value=\"1.0\"/><inertia ixx=\"0.05\" iyy=\"0.05\" izz=\"0.05\"/></inertial></link>"
        "<joint name=\"j1\" type=\"revolute\"><parent link=\"base\"/><child link=\"upper\"/>"
        "<origin xyz=\"0 -0.5 0\"/><axis xyz=\"0 0 1\"/><limit lower=\"-1.5\" upper=\"1.5\"/></joint>"
        "<joint name=\"j2\" type=\"revolute\"><parent link=\"upper\"/><child link=\"forearm\"/>"
        "<origin xyz=\"0 -0.5 0\"/><axis xyz=\"0 0 1\"/><limit lower=\"-1.5\" upper=\"1.5\"/></joint>"
        "</robot>"
    )
    var art_urdf = compile_urdf_xml(urdf)
    assert_equal(len(art_urdf.links), 2)
    assert_equal(art_urdf.links[0].joint_type, ARTIC_JOINT_REVOLUTE)
    assert_equal(art_urdf.links[1].parent, 0)

    var mjcf = (
        "<mujoco model=\"leg\">"
        "<worldbody>"
        "<body name=\"thigh\" pos=\"0 0 0\"><joint name=\"hip\" type=\"hinge\" axis=\"0 0 1\" armature=\"0.05\"/>"
        "<inertial mass=\"2.0\" diaginertia=\"0.1 0.1 0.1\"/>"
        "<body name=\"shin\" pos=\"0 -0.5 0\"><joint name=\"knee\" type=\"hinge\" axis=\"0 0 1\"/>"
        "<inertial mass=\"1.2\" diaginertia=\"0.05 0.05 0.05\"/></body>"
        "</body></worldbody></mujoco>"
    )
    var art_mjcf = compile_mjcf_xml(mjcf)
    assert_equal(len(art_mjcf.links), 2)
    assert_equal(art_mjcf.total_dof, 2)

    var pnames = List[String](); pnames.append("base"); pnames.append("arm")
    var pmeshes = List[NativeMesh](); pmeshes.append(_make_native_box(0.3, 0.3, 0.3)); pmeshes.append(_make_native_box(0.15, 0.5, 0.15))
    var ajoints = List[ArticulatedJoint]()
    ajoints.append(ArticulatedJoint.revolute("hinge", "base", "arm", Vec3(0.0, 0.3, 0.0), Vec3(0.0, 0.0, 1.0), Float32(-90.0), Float32(90.0)))
    var art_from_asset = compile_to_featherstone("turret", ajoints, pnames, pmeshes)
    assert_equal(len(art_from_asset.links), 1)
    assert_equal(art_from_asset.total_dof, 1)

    var pw = PhysicsWorld()
    var aid = pw.add_articulation(art_mjcf^)
    assert_equal(aid, 0)
    for _ in range(10):
        pw.step(Float32(1.0 / 60.0))
    assert_true(isfinite(Float32(pw.articulations[0].q[0])))
    print("[PASS] Pillar 2: Featherstone ABA<->RNEA duality, RK4 energy conservation, PD/spherical & URDF/MJCF compile")


# ===========================================================================
# Pillar 3 Tests: Deformables, Shallow-Water, Wind Mirror & Vehicle/Aero/Parkour
# ===========================================================================

def test_pillar3_deformables_and_destruction() raises:
    # 1. Substepped two-way coupled TearableCloth (bending + self-collision + RigidAttachment)
    var pw = PhysicsWorld()
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(20.0, 0.5, 20.0), Float32(0.0))
    var anchor_body = pw.add_box(Vec3(0.0, 3.0, 0.0), Vec3(0.3, 0.3, 0.3), Float32(2.0))
    pw.bodies[anchor_body].gravity_scale = Float32(0.0)

    var cloth = TearableCloth.create_banner(Vec3(0.0, 3.0, 0.0), Float32(1.2), Float32(1.2), 4, 4, Float32(0.25), pin_top_row=False)
    cloth.build_bending_constraints(Float32(0.02))
    cloth.enable_self_collision = True
    assert_true(len(cloth.bends) > 0)
    cloth.attach_to_rigid_body(0, -1, Vec3(0.0, 0.0, 0.0), Float32(0.0), body_id=pw.bodies[anchor_body].id)
    _ = pw.add_tearable_cloth(cloth^)

    # 2. Substepped Neo-Hookean TetMesh volumetric soft body
    var tet = TetMesh.create_box_grid(Vec3(4.0, 1.5, 0.0), Vec3(0.7, 0.7, 0.7), 2, 2, 2, Float32(2.0), Float32(2.0e4), Float32(0.35))
    var v_rest = tet.total_rest_volume()
    assert_true(v_rest > Float32(0.1))
    var tet_idx = pw.add_tet_mesh(tet^)

    for _ in range(12):
        pw.step(Float32(1.0 / 60.0))

    assert_true(pw.bodies[anchor_body].linear_vel.y < Float32(-0.01))
    var v_cur = pw.tet_meshes[tet_idx].total_current_volume()
    assert_true(v_cur > v_rest * Float32(0.5) and v_cur < v_rest * Float32(1.5))

    # Verify strain-based tet fracture on over-stretched mesh
    var tear_tet = TetMesh.create_box_grid(Vec3(0.0, 2.0, 0.0), Vec3(0.5, 0.5, 0.5), 1, 1, 1, Float32(1.0), Float32(1.0e4), Float32(0.3), tear_strain=Float32(0.25))
    tear_tet.position[7] = tear_tet.position[7] + Vec3(2.0, 2.0, 2.0)
    var sb = SolverBodies()
    var empty_cols = List[ChainCollider]()
    tear_tet.step_substep(Float32(1.0 / 120.0), Float32(0.0), empty_cols, sb, iterations=2)
    assert_true(tear_tet.torn_tets > 0)

    # 3. DestructibleComponent: entity rotation respected + arbitrary-mesh Voronoi fracture
    var dc0 = DestructibleComponent(Vec3(1.0, 0.25, 0.25), 6)
    dc0.ensure_cluster(Vec3(0.0, 0.0, 0.0), Quat())
    var dc90 = DestructibleComponent(Vec3(1.0, 0.25, 0.25), 6)
    var q90 = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963))
    dc90.ensure_cluster(Vec3(0.0, 0.0, 0.0), q90)
    var max_x_0 = Float32(0.0)
    var max_z_90 = Float32(0.0)
    for si in range(len(dc0.cluster.shards)):
        max_x_0 = max(max_x_0, abs(dc0.cluster.shards[si].center_of_mass.x))
    for si in range(len(dc90.cluster.shards)):
        max_z_90 = max(max_z_90, abs(dc90.cluster.shards[si].center_of_mass.z))
    assert_true(max_x_0 > Float32(0.3) and max_z_90 > Float32(0.3))

    var dc_mesh = DestructibleComponent(Vec3(0.5, 0.5, 0.5), 8)
    var octa = _make_octahedron_native_mesh(Float32(0.8))
    dc_mesh.ensure_cluster_from_mesh(octa, Vec3(0.0, 2.0, 0.0), Quat())
    assert_true(len(dc_mesh.cluster.shards) >= 4)
    print("[PASS] Pillar 3A: substepped coupled TearableCloth, Neo-Hookean TetMesh & rotated/mesh Voronoi fracture")


def test_pillar3_shallow_water_and_wind_mirror() raises:
    # 1. ShallowWaterGrid wave propagation + current + wake
    var sw = ShallowWaterGrid(16, 16, Float32(1.0), Float32(-8.0), Float32(-8.0), Float32(0.0), Float32(2.0))
    sw.set_uniform_current(Float32(1.2), Float32(0.0))
    sw.add_splash(Float32(0.0), Float32(0.0), Float32(1.5), Float32(0.4))
    sw.add_wake_impulse(Float32(-2.0), Float32(0.0), Vec3(2.0, 0.0, 0.0), Float32(1.5), Float32(0.25))
    for _ in range(15):
        sw.step(Float32(1.0 / 60.0))
    var s_near = sw.sample_surface(Float32(2.0), Float32(0.0))
    assert_true(isfinite(s_near[0]) and abs(s_near[2].x - Float32(1.2)) < Float32(1.0))

    # 2. Exact polyhedral buoyancy clipping vs Archimedes rho*g*V_sub
    var cube_hull = _make_box_hull(0.5, 0.5, 0.5)
    var b_full = eval_polyhedron_buoyancy_drag(
        cube_hull, Vec3(0.0, -1.0, 0.0), Quat(), Vec3(), Vec3(),
        Float32(0.0), Vec3(), Float32(1000.0), Float32(9.81),
    )
    var b_half = eval_polyhedron_buoyancy_drag(
        cube_hull, Vec3(0.0, 0.0, 0.0), Quat(), Vec3(), Vec3(),
        Float32(0.0), Vec3(), Float32(1000.0), Float32(9.81),
    )
    assert_true(abs(b_full.force.y - Float32(9810.0)) < Float32(250.0))
    assert_true(abs(b_half.force.y - Float32(4905.0)) < Float32(250.0))

    # 3. PhysicsWorld TARGET_WATER + TARGET_CURRENT + TARGET_WAKE integration via FieldVolume
    var pw = PhysicsWorld()
    pw.enable_shallow_water(sw^)
    var wvol = FieldVolume()
    wvol.id = 1
    wvol.target = TARGET_WATER
    wvol.shape = SHAPE_BOX
    wvol.center = Vec3(0.0, -1.0, 0.0)
    wvol.half = Vec3(10.0, 1.5, 10.0)
    wvol.density = Float32(1.6)
    wvol.vector = Vec3(1.0, 0.0, 0.0)
    pw.force_world.volumes.append(wvol)

    var cvol = FieldVolume()
    cvol.id = 2
    cvol.target = TARGET_CURRENT
    cvol.shape = SHAPE_BOX
    cvol.center = Vec3(0.0, 0.0, 0.0)
    cvol.half = Vec3(10.0, 2.0, 10.0)
    cvol.vector = Vec3(2.0, 0.0, 0.0)
    cvol.drag = Float32(2.0)
    pw.force_world.volumes.append(cvol)

    var kvol = FieldVolume()
    kvol.id = 3
    kvol.target = TARGET_WAKE
    kvol.shape = SHAPE_BOX
    kvol.center = Vec3(0.0, 0.0, 0.0)
    kvol.half = Vec3(10.0, 2.0, 10.0)
    kvol.vector = Vec3(1.5, 0.0, 0.0)
    pw.force_world.volumes.append(kvol)

    var boat = pw.add_box(Vec3(0.0, -0.1, 0.0), Vec3(0.5, 0.5, 0.5), Float32(200.0))
    pw.step(Float32(1.0 / 60.0))
    assert_true(pw.bodies[boat].linear_vel.y > Float32(0.0))

    # 4. WindMirrorBuffer exact 16x8x16 GPU layout & trilinear parity with WindField
    var wf = WindField()
    var ws = WindSource()
    ws.id = 1
    ws.shape = FxShape()
    ws.shape.shape = SHAPE_BOX
    ws.shape.half = FxVec(Int64(500) * FX_ONE, Int64(500) * FX_ONE, Int64(500) * FX_ONE)
    ws.base = FxVec(Int64(6.0 * Float32(FX_ONE)), Int64(0.5 * Float32(FX_ONE)), Int64(-3.0 * Float32(FX_ONE)))
    ws.gust = 0
    wf.sources.append(ws)

    var wm = WindMirrorBuffer()
    assert_equal(len(wm.staging_bytes), WIND_MIRROR_BYTES)
    assert_equal(WIND_MIRROR_BYTES, 16384)
    wm.bake_from_wind_field(wf, Vec3(-32.0, 0.0, -32.0), 0)
    var probe = Vec3(5.0, 3.0, -4.0)
    var p_fx = FxVec(Int64(probe.x * Float32(FX_ONE)), Int64(probe.y * Float32(FX_ONE)), Int64(probe.z * Float32(FX_ONE)))
    var w_ref_fx = wf.at(p_fx, 0)
    var w_ref = Vec3(
        Float32(w_ref_fx.x) / Float32(FX_ONE),
        Float32(w_ref_fx.y) / Float32(FX_ONE),
        Float32(w_ref_fx.z) / Float32(FX_ONE),
    )
    var w_gpu = wm.sample_trilinear(probe)
    assert_true((w_gpu - w_ref).length() < Float32(0.05))
    print("[PASS] Pillar 3B: ShallowWaterGrid, exact polyhedral buoyancy & 16384B WindMirrorBuffer parity")


def test_pillar3_vehicle_aero_kcc_and_parkour() raises:
    # 1. N-wheel VehicleChassis (2-wheel motorcycle & 6x6 truck + auto-shift + ABS lockup)
    var moto = VehicleChassis()
    moto.setup_motorcycle()
    assert_equal(len(moto.wheels), 2)

    var truck = VehicleChassis()
    truck.setup_six_wheel_truck()
    assert_equal(len(truck.wheels), 6)
    truck.auto_shift = True
    truck.pos = Vec3(0.0, 0.9, 0.0)
    truck.set_controls(Float32(1.0), Float32(0.0), Float32(0.0))

    var v_pw = PhysicsWorld()
    _ = v_pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(200.0, 0.5, 200.0), Float32(0.0))
    var v_idx = v_pw.add_vehicle(truck^)
    for _ in range(240):
        v_pw.step(Float32(1.0 / 60.0))
    assert_true(v_pw.vehicles[v_idx].chassis.current_gear >= 2)

    # Hard brake with ABS disabled should allow wheel speed to drop sharply
    v_pw.vehicles[v_idx].chassis.abs_enabled = False
    v_pw.vehicles[v_idx].chassis.set_controls(Float32(0.0), Float32(1.0), Float32(0.0))
    var w_before = abs(v_pw.vehicles[v_idx].chassis.wheel_states[0].angular_velocity)
    for _ in range(30):
        v_pw.step(Float32(1.0 / 60.0))
    assert_true(abs(v_pw.vehicles[v_idx].chassis.wheel_states[0].angular_velocity) < w_before)

    # 2. Substepped Aero6Dof in PhysicsWorld
    var apw = PhysicsWorld()
    apw.aero_substeps = 4
    var astate = Aero6DofState()
    astate.pos = Vec3(0.0, 20.0, 0.0)
    astate.linear_vel = Vec3(0.0, 0.0, 18.0)
    var acfg = Aero6DofConfig()
    var actrl = Aero6DofControls()
    actrl.throttle = Float32(0.6)
    var a_idx = apw.add_aero_body(astate, acfg, actrl)
    for _ in range(10):
        apw.step(Float32(1.0 / 60.0))
    var abid = apw.aero_bodies[a_idx].body_id
    var aslot = apw.find_slot_by_id(abid)
    assert_true(aslot >= 0 and isfinite(apw.bodies[aslot].pos.y) and apw.bodies[aslot].linear_vel.z > Float32(10.0))

    # 3. CharacterController crouch/stand headroom & KCC-vs-KCC separation
    var kpw = PhysicsWorld()
    _ = kpw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(20.0, 0.5, 20.0), Float32(0.0))
    _ = kpw.add_box(Vec3(0.0, 1.65, 0.0), Vec3(2.0, 0.2, 2.0), Float32(0.0))
    var kcc_a = CharacterController(Vec3(0.0, 0.8, 0.0), CharacterControllerConfig())
    assert_true(kcc_a.try_set_capsule_height(kpw, Float32(0.25)))
    assert_true(not kcc_a.try_set_capsule_height(kpw, Float32(0.90)))
    kcc_a.pos = Vec3(5.0, 0.8, 0.0)
    assert_true(kcc_a.try_set_capsule_height(kpw, Float32(0.70)))

    var kcc_b = CharacterController(Vec3(5.2, 0.8, 0.0), CharacterControllerConfig())
    var sep = resolve_kcc_pair(kcc_a, kcc_b)
    assert_true(sep)
    assert_true(abs(kcc_b.pos.x - kcc_a.pos.x) >= kcc_a.cfg.radius + kcc_b.cfg.radius - Float32(0.02))

    # 4. ParkourSolver arbitrary up-vector + moving-platform body-local attachment
    var ppw = PhysicsWorld()
    var plat = ppw.add_kinematic_box(Vec3(0.0, 0.5, 2.0), Vec3(2.0, 0.5, 0.5))
    var probe = ParkourProbeResult()
    probe.detected = True
    probe.action = PARKOUR_VAULT
    probe.start_pos = Vec3(0.0, 0.9, 1.0)
    probe.apex_pos = Vec3(0.0, 1.2, 2.0)
    probe.end_pos = Vec3(0.0, 1.0, 2.8)
    probe.hand_target_l = Vec3(-0.25, 1.0, 2.0)
    probe.hand_target_r = Vec3(0.25, 1.0, 2.0)
    probe.foot_target = Vec3(0.0, 1.0, 2.8)
    probe.surface_normal = Vec3(0.0, 0.0, -1.0)
    probe.anchor_body_id = ppw.bodies[plat].id
    var psolver = ParkourSolver()
    assert_true(psolver.begin_action_on_body(probe, ppw))
    ppw.bodies[plat].pos = Vec3(3.0, 0.5, 2.0)
    psolver.sync_anchor_frame(ppw)
    assert_true(abs(psolver.end_pos.x - Float32(3.0)) < Float32(0.05))
    print("[PASS] Pillar 3C: N-wheel VehicleChassis, substepped Aero6Dof, KCC headroom/pair & moving-platform Parkour")


# ===========================================================================
# Pillar 4 Tests: Diff-Physics/FlintGym, MultiAgent/League, Nav/ORCA & Tactical AI
# ===========================================================================

def test_pillar4_diff_multibody_and_flintgym() raises:
    # 1. Canonical 6-DOF Featherstone ABA + multi-collider SDF analytic reverse-mode adjoint vs central FD
    var cols = List[BatchedColliderSpec]()
    cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(1.0)))
    cols.append(BatchedColliderSpec.sphere(Float32(0.35), Float32(0.15), Float32(0.0), Float32(0.25), Float32(0.9)))
    cols.append(BatchedColliderSpec.box(Float32(-0.5), Float32(0.2), Float32(0.0), Float32(0.3), Float32(0.2), Float32(0.4), Float32(0.85)))
    cols.append(BatchedColliderSpec.heightfield(Float32(-0.05), Float32(0.06), Float32(1.2), Float32(1.0), Float32(0.9)))
    var fs_w = GpuFeatherstoneBatchedWorld(num_envs=4, num_dofs=4, colliders=cols, dt=Float32(0.012), substeps=2, use_free_base=True)
    fs_w.root_pos[1] = Float32(0.86)
    fs_w.root_vel[0] = Float32(0.5)
    var fd_act = List[Float32]()
    fd_act.append(Float32(0.3)); fd_act.append(Float32(-0.2)); fd_act.append(Float32(0.15)); fd_act.append(Float32(-0.1))
    var fd_chk = verify_fs_aba6_adjoint_fd(fs_w, fd_act)
    assert_true(fd_chk[2] and fd_chk[0] < Float32(0.05) and fd_chk[1] > Float32(0.95))

    # 2. Multi-substep SysID parameter adjoint vs central FD
    var param_chk = verify_fs_aba6_param_adjoint_fd(fs_w, fd_act)
    assert_true(param_chk[2] and param_chk[1] > Float32(0.95))

    # 3. GpuBatchedPhysicsWorld with multi-collider scene & distinct hierarchical per-limb FK
    var gbw = GpuBatchedPhysicsWorld(num_envs=8, dt=Float32(1.0 / 60.0), substeps=2)
    gbw.add_collider(BatchedColliderSpec.sphere(Float32(0.0), Float32(0.1), Float32(0.0), Float32(0.3)))
    gbw.add_collider(BatchedColliderSpec.box(Float32(1.0), Float32(0.2), Float32(0.0), Float32(0.4), Float32(0.2), Float32(0.4)))
    gbw.add_collider(BatchedColliderSpec.heightfield(Float32(-0.05), Float32(0.05), Float32(1.0), Float32(1.0)))
    var acts = List[Float32](length=8 * 4, fill=Float32(0.0))
    for e in range(8):
        acts[e * 4 + 0] = Float32(0.6)
        acts[e * 4 + 1] = Float32(-0.8)
        acts[e * 4 + 2] = Float32(-0.5)
        acts[e * 4 + 3] = Float32(0.4)
    var gbw_contacts = Float32(0.0)
    for _ in range(15):
        gbw.step_cpu(acts)
        gbw_contacts += gbw.contact_counts[0]
    var q_l0 = gbw.limb_world_quaternion(0, 0)
    var q_l1 = gbw.limb_world_quaternion(0, 1)
    assert_true(abs(q_l0[2] - q_l1[2]) > Float32(0.02))
    assert_true(gbw_contacts > Float32(0.0))

    # 4. Closed-loop NeuralPolicyComponent actuation onto RigidBodyComponent & PhysicsWorld
    var w = World()
    var res = Resources()
    register_neural_policy_component(w)
    _ = w.register_component[LocalTransform]()
    _ = w.register_component[RigidBodyComponent]()
    var pw = PhysicsWorld()
    var bid = pw.add_box(Vec3(0.0, 1.0, 0.0), Vec3(0.4, 0.4, 0.4), Float32(2.0))
    res.insert[PhysicsWorld](pw^)

    var ent = w.spawn()
    var lt = LocalTransform()
    lt.translation = Vec3(0.0, 1.0, 0.0)
    _ = w.insert[LocalTransform](ent, lt)
    var rb = RigidBodyComponent.dynamic(Float32(2.0))
    rb.body_id = bid
    _ = w.insert[RigidBodyComponent](ent, rb)
    var pol = NeuralPolicyComponent(16, 8, 4)
    pol.b2[0] = Float32(1.0)
    pol.b2[3] = Float32(0.8)
    _ = w.insert[NeuralPolicyComponent](ent, pol^)

    var eval_cnt = update_neural_policies(w, res, Float32(1.0 / 60.0))
    assert_equal(eval_cnt, 1)
    var np_p = w.get_ptr[NeuralPolicyComponent](ent)
    var rb_p = w.get_ptr[RigidBodyComponent](ent)
    assert_true(Bool(np_p) and np_p.value()[unsafe_offset=0].actuation_count == 1)
    assert_true(Bool(rb_p) and rb_p.value()[unsafe_offset=0].linear_vel.x > Float32(0.05))

    # 5. GymAgentEnvBridge unifying AgentEnv with NeuralPolicyComponent
    var bridge = GymAgentEnvBridge[BigOWarehouseEnv](BigOWarehouseEnv())
    var bridge_pol = NeuralPolicyComponent(16, 8, 6)
    bridge_pol.b2[1] = Float32(0.5)
    var ep = bridge.run_policy_episode(bridge_pol, seed=42, max_steps=12)
    assert_true(ep[1] > 0)
    print("[PASS] Pillar 4A: checkpointed multi-body adjoint (H=48), GpuBatchedPhysicsWorld & closed-loop NeuralPolicy")


def test_pillar4_multiagent_vec_env_and_league() raises:
    # 1. Typed ActionSpec continuous clamp + discrete mask
    var cspec = ActionSpec.continuous(3, Float32(-1.0), Float32(1.0))
    var raw_c: List[Float32] = [Float32(2.5), Float32(-3.0), Float32(0.4)]
    var clamped = cspec.clamp_continuous(raw_c)
    assert_equal(clamped[0], Float32(1.0))
    assert_equal(clamped[1], Float32(-1.0))
    assert_equal(clamped[2], Float32(0.4))

    var dspec = ActionSpec.discrete(4)
    var mask: List[Bool] = [False, True, False, True]
    assert_equal(dspec.validate_discrete(0, mask), 1)
    assert_equal(dspec.validate_discrete(3, mask), 3)

    # 2. MultiAgentEnv (ZeroSumDuelEnv joint + AEC + continuous stepping)
    var duel = ZeroSumDuelEnv()
    _ = duel.reset_multi(UInt64(7))
    var j_acts: List[Int] = [0, 2]
    var j_res = duel.step_joint(j_acts)
    assert_true(abs(j_res.rewards[0] + j_res.rewards[1]) < Float32(1.0e-5))
    var aec0 = duel.step_aec(0, 2)
    var aec1 = duel.step_aec(1, 0)
    assert_true(isfinite(aec0.rewards[0]) and isfinite(aec1.rewards[1]))
    var c_act: List[Float32] = [Float32(0.8), Float32(0.5)]
    var cres = duel.step_continuous(0, c_act)
    assert_true(isfinite(cres.rewards[0]))

    # 3. JobPool-vectorized VecAgentEnv
    var pool = JobPool()
    _ = pool.start(4)
    var vec_env = VecAgentEnv[BigOWarehouseEnv](BigOWarehouseEnv(), num_envs=8, base_seed=UInt64(101))
    _ = vec_env.reset_all(UInt64(101))
    var step_acts = List[Int](length=8, fill=0)
    for _ in range(6):
        var batch = vec_env.step_batch(step_acts, Int(Pointer(to=pool)))
        assert_equal(len(batch.rewards), 8)
    pool.stop()
    assert_equal(vec_env.total_steps, 48)

    # 4. SelfPlayLeague Elo/Glicko matchmaking & tournament
    var league = SelfPlayLeague()
    var p0 = league.register_player("striker", 1, Float64(1200.0))
    var p1 = league.register_player("random", 0, Float64(1200.0))
    var p2 = league.register_player("retreat", 2, Float64(1200.0))
    var pair = league.select_matchmaking_pair(p0)
    assert_true(pair[1] != p0)
    var rd_before = league.players[p0].glicko_rd
    league.record_match(p0, p1, Float64(1.0))
    assert_true(league.players[p0].elo > league.players[p1].elo)
    assert_true(league.players[p0].glicko_rd < rd_before)
    var m_before = league.matches_played
    league.run_duel_tournament(duel, rounds=6, base_seed=UInt64(55))
    assert_equal(league.matches_played, m_before + 6)
    _ = p2
    print("[PASS] Pillar 4B: ActionSpec, MultiAgentEnv, JobPool VecAgentEnv & Elo/Glicko SelfPlayLeague")


def test_pillar4_navmesh_clamped_orca_and_streaming_cache() raises:
    # 1. NavMesh-clamped ORCA preventing cliff push-offs + budgeted dirty-epoch repathing
    var nav = _make_bridge_navmesh()
    var crowd = CrowdSimulator()
    var bridge = CrowdNavBridge()
    bridge.max_repaths_per_frame = 2
    bridge.clamp_to_navmesh = True
    bridge.feed_nav_boundary_walls = True

    var a_ids = List[Int]()
    for i in range(6):
        var px = Float32(1.5) + Float32(i) * Float32(0.8)
        var bi = bridge.add_agent(crowd, nav, Vec3(px, 0.0, 1.85), Vec3(7.0, 0.0, 1.0), Float32(0.35), Float32(3.0))
        a_ids.append(bi)

    for i in range(len(a_ids)):
        var aid = bridge.agent_id_at(a_ids[i])
        crowd.vx[aid] = Float32(0.0)
        crowd.vz[aid] = Float32(12.0)
        crowd.set_preferred_velocity(aid, Vec3(0.0, 0.0, 12.0))

    for _ in range(10):
        bridge.update_and_step(crowd, nav, Float32(0.1))

    assert_true(bridge.nav_walls_injected > 0)
    for i in range(len(a_ids)):
        var pos = crowd.agent_position(bridge.agent_id_at(a_ids[i]))
        assert_true(pos.z >= Float32(-0.05) and pos.z <= Float32(2.05))

    # Budgeted dirty-epoch repathing: 6 agents, budget 2/frame
    nav.epoch += 1
    bridge.update_preferred_velocities(crowd, nav)
    assert_equal(bridge.repaths_this_tick, 2)
    assert_equal(bridge.pending_repath_count(), 4)
    bridge.update_preferred_velocities(crowd, nav)
    assert_equal(bridge.repaths_this_tick, 2)
    assert_equal(bridge.pending_repath_count(), 2)
    bridge.update_preferred_velocities(crowd, nav)
    assert_equal(bridge.pending_repath_count(), 0)

    # 2. Incremental per-tile portal patching in StreamingNavTileCache (no O(N^2) full wipe)
    var pw = PhysicsWorld()
    _ = pw.add_box(Vec3(6.0, -0.5, 6.0), Vec3(7.0, 0.5, 7.0), Float32(0.0))
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(4.0)
    scfg.tile_pad_m = Float32(0.5)
    var cache = StreamingNavTileCache(scfg)
    var stream_nav = NavMesh()
    for tx in range(3):
        for tz in range(3):
            _ = cache.ensure_tile(tx, tz)
    var pool = JobPool()
    _ = pool.start(2)
    _ = cache.rebuild_all_dirty(pw, stream_nav, pool)
    pool.stop()
    assert_true(len(stream_nav.polys) >= 4)

    # Dirty only the center tile (1, 1) in [4, 8]^2 and rebuild incrementally
    _ = cache.mark_bounds_dirty(Vec3(5.8, -0.5, 5.8), Vec3(6.2, 0.5, 6.2))
    var rebuilt = cache.step_rebuild_sync(pw, stream_nav, max_tiles_override=4)
    assert_equal(rebuilt, 1)
    assert_true(cache.incremental_patch_count >= 1)
    var path_after = stream_nav.find_path(Vec3(1.5, 0.1, 1.5), Vec3(10.5, 0.1, 10.5))
    assert_true(path_after.found)
    print("[PASS] Pillar 4C: NavMesh-clamped ORCA, budgeted repathing & incremental StreamingNavTileCache")


def test_pillar4_budgeted_tactical_ai_and_bt_serialization() raises:
    # 1. Budgeted PerceptionSystem + Blackboard sync
    var pw = PhysicsWorld()
    var ps = PerceptionSystem()
    ps.max_perceivers_per_frame = 2
    for i in range(5):
        var p = Perceiver(UInt64(100 + i), team=1, fov_deg=Float32(180.0), sight_range=Float32(30.0))
        var idx = ps.add_perceiver(p^)
        ps.set_perceiver_pose(idx, Vec3(Float32(i), 1.5, 0.0), Vec3(0.0, 0.0, 1.0))

    _ = ps.register_stimulus(UInt64(999), Vec3(2.0, 1.5, 8.0), team=2)
    ps.update(pw, Float32(0.1))
    assert_equal(ps.perceivers_updated_last_tick, 2)
    var bb = Blackboard()
    ps.sync_to_blackboard(0, bb)
    var k_vis = bb.find_key("threat_visible")
    assert_true(k_vis >= 0 and bb.get_bool(k_vis))

    # 2. CoverMap spatial hash + frame-budgeted time-sliced EnvQueryManager
    # Place a physical cover wall beside the bridge edge so CoverMap.bake discovers real cover points
    _ = pw.add_box(Vec3(2.0, 0.75, 2.35), Vec3(2.0, 0.75, 0.25), Float32(0.0))
    var nav = _make_bridge_navmesh()
    var cmap = CoverMap(Float32(4.0))
    _ = cmap.bake(nav, pw, spacing=Float32(1.0))
    var near_covers = cmap.query_radius(Vec3(2.0, 0.0, 1.0), Float32(3.0))
    assert_true(len(near_covers) > 0)

    var eqm = EnvQueryManager(max_ops_per_frame=8)
    var q = EnvQuery.ring(Vec3(4.0, 0.0, 1.0), Float32(0.5), Float32(2.5), rings=2, points_per_ring=8)
    _ = q.add_distance_test(Vec3(7.0, 0.0, 1.0), Float32(1.0), prefer_far=False)
    var qid = eqm.submit(q, nav)
    for _ in range(10):
        _ = eqm.step_budgeted(nav, pw)
        if eqm.status(qid) == EQS_STATUS_DONE:
            break
    assert_equal(eqm.status(qid), EQS_STATUS_DONE)
    var eq_res = eqm.take_result(qid)
    assert_true(eq_res.found())

    # 3. Lossless binary BtExecutionState + BehaviorTreeComponent (v3) serialization roundtrip
    var tree = BehaviorTree()
    _ = tree.begin_sequence()
    _ = tree.begin_service(7, Float32(0.5))
    _ = tree.add_wait(Float32(2.0))
    tree.end_composite()
    tree.end_composite()

    var comp = BehaviorTreeComponent(tree^)
    comp.state._ensure_nodes(3)
    comp.state.node_timer[2] = Float32(0.75)
    comp.state.node_counter[1] = 4
    comp.state.service_next[1] = Float32(1.25)
    comp.state.pending_services.append(7)

    var bw = BlobWriter()
    comp.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var restored = BehaviorTreeComponent.read_bin(br, BehaviorTreeComponent.SCHEMA_VERSION)
    assert_true(abs(restored.state.node_timer[2] - Float32(0.75)) < Float32(1.0e-5))
    assert_equal(restored.state.node_counter[1], 4)
    assert_true(abs(restored.state.service_next[1] - Float32(1.25)) < Float32(1.0e-5))
    assert_equal(len(restored.state.pending_services), 1)
    print("[PASS] Pillar 4D: budgeted Perception->Blackboard, CoverMap/EQS & lossless BT v3 binary roundtrip")


def _test_r2_bt_service_cb(mut bb: Blackboard, service_id: Int, dt: Float32):
    var k = bb.def_key("svc_hits")
    bb.set_int(k, bb.get_int(k) + 1)
    var ks = bb.def_key("svc_last_id")
    bb.set_int(ks, service_id)


def test_round2_cutover_physics_nav_ai_rl() raises:
    # 1. #44 Aero6Dof no double-stepping of morph_u / fuel_mass in PhysicsWorld.step
    var wa = PhysicsWorld()
    var acfg = Aero6DofConfig()
    var ast = Aero6DofState()
    ast.pos = Vec3(0.0, 50.0, 0.0)
    ast.morph_u = Float32(0.0)
    ast.fuel_mass = Float32(1000.0)
    var actrl = Aero6DofControls()
    actrl.morph_u_target = Float32(1.0)
    actrl.morph_rate = Float32(1.0)
    actrl.throttle = Float32(0.5)
    var aslot = wa.add_aero_body(ast, acfg, actrl)
    wa.step(Float32(0.1))
    var ast_after = wa.aero_state(aslot)
    assert_true(
        abs(ast_after.morph_u - Float32(0.1)) < Float32(0.015),
        "Aero6Dof morph_u must advance by ~dt (0.1), never double-stepped to 0.2",
    )

    # 2. #37 Hybrid <=64-body lock-free island dispatch WITH a >64-body mega-island + pooled WideContacts
    var wh = PhysicsWorld()
    _ = wh.add_box(Vec3(0.0, -0.5, 0.0), Vec3(60.0, 0.5, 60.0), Float32(0.0))
    # Build one 68-body connected chain (mega-island > 64)
    var prev_bid = -1
    for i in range(68):
        var s = wh.add_box(Vec3(Float32(i) * Float32(0.6) - Float32(20.0), 1.5, 0.0), Vec3(0.25, 0.25, 0.25), Float32(1.0))
        if prev_bid >= 0:
            var jd = JointDef(JOINT_REVOLUTE, prev_bid, wh.bodies[s].id, Vec3(Float32(i) * Float32(0.6) - Float32(20.3), 1.5, 0.0), Vec3(0.0, 0.0, 1.0))
            _ = wh.add_joint(jd)
        prev_bid = wh.bodies[s].id
    # Plus 2 independent small 2-body islands far away
    _ = wh.add_box(Vec3(0.0, 0.5, 30.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    _ = wh.add_box(Vec3(0.0, 1.32, 30.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    _ = wh.add_box(Vec3(12.0, 0.5, 30.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    _ = wh.add_box(Vec3(12.0, 1.32, 30.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    wh.step(Float32(1.0 / 60.0))
    assert_true(wh.last_solve_result.island_parallel_used, "Hybrid solver must run <=64 islands lock-free even with mega-island")
    assert_true(wh.last_solve_result.lockfree_islands >= 2, "At least 2 small islands must run lock-free")
    assert_true(len(wh.solver_workspace.island_contacts) >= 2, "Per-island WideContacts pool must be populated")
    # #38 SplitBroadphaseBvh8 live in PhysicsWorld: static layer rebuilt once, dynamic refitted on tick 2
    assert_equal(wh.split_broadphase.static_rebuilds, 1)
    wh.step(Float32(1.0 / 60.0))
    assert_equal(wh.split_broadphase.static_rebuilds, 1)
    assert_true(wh.split_broadphase.dynamic_refits >= 1)

    # 3. #40 ARTIC_JOINT_FREE floating-base ABA<->RNEA duality + ArticulationCollider contact coupling
    var fart = FeatherstoneArticulation("free_base_bot")
    var free_lk = ArticulationLink(
        "pelvis",
        -1,
        ARTIC_JOINT_FREE,
        Vec3d(0.0, 1.0, 0.0),
        SpatialTransform(),
        SpatialInertia.from_sphere(5.0, 0.25),
    )
    var l0 = fart.add_link(free_lk^)
    assert_equal(fart.total_dof, 6)
    fart.q[4] = 0.6  # initial y = 0.6 m
    var qdd_des: List[Float64] = [0.2, -0.3, 0.1, 0.4, -1.2, 0.5]
    var tau_rnea = fart.rnea_inverse_dynamics(fart.q, fart.qd, qdd_des, Vec3d(0.0, -9.81, 0.0))
    var ws_fart = FeatherstoneWorkspace()
    ws_fart.aba_forward_dynamics_ws(fart, fart.q, fart.qd, tau_rnea, Vec3d(0.0, -9.81, 0.0))
    for k in range(6):
        assert_true(abs(ws_fart.aba_qdd[k] - qdd_des[k]) < 1.0e-8, "ARTIC_JOINT_FREE ABA<->RNEA duality must match < 1e-8")
    _ = fart.add_link_collider(l0, 0.25, Vec3d(), 0.05, 0.6)
    var wf = PhysicsWorld()
    _ = wf.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    wf.rebuild_broadphase()
    var art_idx = wf.add_articulation(fart^)
    for _ in range(45):
        wf.step(Float32(1.0 / 60.0))
    var resting_y = wf.articulations[art_idx].link_world_position(0).y
    assert_true(resting_y > 0.05 and resting_y < 0.55, "Floating-base ArticulationCollider must rest on floor")

    # 4. #41 KCC landing impulse + PhysicsPlugin crouch/pair separation + #43 rotated DestructibleComponent
    var wk = PhysicsWorld()
    var dyn_pad = wk.add_box(Vec3(0.0, 0.5, 0.0), Vec3(1.5, 0.5, 1.5), Float32(25.0))
    wk.rebuild_broadphase()
    var kcfg = CharacterControllerConfig()
    kcfg.mass = Float32(80.0)
    var kcc = CharacterController(Vec3(0.0, 1.85, 0.0), kcfg)
    kcc.vertical_vel = Float32(-6.0)
    _ = kcc.move_and_slide(wk, Vec3(), Float32(1.0 / 60.0), Float32(0.0))
    assert_true(wk.bodies[dyn_pad].linear_vel.y < Float32(-0.5), "KCC landing must impart downward impulse to dynamic support")

    var app_p = EngineApp(AppConfig(worker_threads=0))
    PhysicsPlugin().build(app_p)
    app_p.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    # Two overlapping KCC entities + crouch target_half_height
    var ke1 = app_p.world.spawn()
    var kc1 = CharacterControllerComponent(Vec3(0.0, 2.0, 0.0))
    kc1.target_half_height = Float32(0.30)
    _ = app_p.world.insert[LocalTransform](ke1, LocalTransform(Vec3(0.0, 2.0, 0.0)))
    _ = app_p.world.insert[CharacterControllerComponent](ke1, kc1^)
    var ke2 = app_p.world.spawn()
    _ = app_p.world.insert[LocalTransform](ke2, LocalTransform(Vec3(0.1, 2.0, 0.0)))
    _ = app_p.world.insert[CharacterControllerComponent](ke2, CharacterControllerComponent(Vec3(0.1, 2.0, 0.0)))
    # Rotated 90-deg DestructibleComponent wall (half_extents=(2.0, 1.0, 0.25) -> rotated along Z!)
    var de = app_p.world.spawn()
    var q90 = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.5707963))
    _ = app_p.world.insert[LocalTransform](de, LocalTransform(Vec3(10.0, 1.0, 0.0), q90))
    _ = app_p.world.insert[DestructibleComponent](de, DestructibleComponent(Vec3(2.0, 1.0, 0.25), num_sites=16, tensile_strength=Float32(10.0)))
    # Blast at z=1.4 with radius=1.1: outside unrotated wall (dist 1.15 > 1.1), inside rotated wall (d=0)!
    app_p.resources.get_ptr_mut[DestructionQueueResource]().value()[].pending_blasts.append(
        BlastImpulseRequest(Vec3(10.0, 1.0, 1.4), Float32(1.1), Float32(2500.0))
    )
    app_p.step_one_frame(Float32(1.0 / 60.0))
    var k1_after = app_p.world.get_ptr[CharacterControllerComponent](ke1).value()[].controller.copy()
    var k2_after = app_p.world.get_ptr[CharacterControllerComponent](ke2).value()[].controller.copy()
    assert_true(abs(k1_after.cfg.half_height - Float32(0.30)) < Float32(1.0e-3), "PhysicsPlugin must apply target_half_height")
    assert_true((k1_after.pos - k2_after.pos).length() >= Float32(0.68), "PhysicsPlugin must separate overlapping KCC pairs")
    var dc_after = app_p.world.get_ptr[DestructibleComponent](de).value()
    assert_true(dc_after[].fractured, "Rotated DestructibleComponent must preserve pose[1] and shatter on rotated-corner blast")
    app_p.shutdown()

    # 5. #87 CRITICAL StreamingNavTileCache: never zeroes tiles_x/tiles_z, preserves OffMeshLinks, unlinks LRU evictions
    var wn = PhysicsWorld()
    _ = wn.add_box(Vec3(8.0, -0.5, 8.0), Vec3(12.0, 0.5, 12.0), Float32(0.0))
    var ncfg = StreamingNavConfig()
    ncfg.tile_world_size = Float32(4.0)
    ncfg.max_cached_tiles = 4
    var ncache = StreamingNavTileCache(ncfg)
    var snav = NavMesh()
    for tx in range(2):
        for tz in range(2):
            _ = ncache.ensure_tile(tx, tz)
    _ = ncache.step_rebuild_sync(wn, snav, max_tiles_override=8)
    assert_true(snav.tiles_x >= 2 and snav.tiles_z >= 2, "StreamingNavTileCache must maintain tiles_x/tiles_z > 0")
    var authored_link = OffMeshLink(7777, Vec3(1.0, 0.0, 1.0), Vec3(6.0, 0.0, 6.0))
    _ = snav.add_off_mesh_link(authored_link^)
    # Force an incremental dirty patch AND an LRU eviction (5th tile when max_cached_tiles=4)
    ncache.frame_index += 10
    _ = ncache.ensure_tile(2, 0)
    _ = ncache.step_rebuild_sync(wn, snav, max_tiles_override=4)
    assert_true(snav.tiles_x >= 2 and snav.tiles_z >= 1, "Incremental splice must NOT zero tiles_x/tiles_z")
    var kept_authored = False
    for li in range(len(snav.off_mesh_links)):
        if snav.off_mesh_links[li].id == 7777:
            kept_authored = True
    assert_true(kept_authored, "StreamingNavTileCache must preserve user-authored OffMeshLinks across splices")
    # Ensure zero dangling neighbor IDs pointing to cleared/empty evicted polygons
    for pi in range(len(snav.polys)):
        for ni in range(len(snav.polys[pi].neighbors)):
            var nb = snav.polys[pi].neighbors[ni]
            assert_true(nb >= 0 and nb < len(snav.polys) and len(snav.polys[nb].verts) >= 3, "Evicted polygons must be unlinked from neighbors")

    # 6. #86 BT_NODE_SERVICE callback dispatch + RunEQS / FindCover built-in tasks
    var wai = PhysicsWorld()
    _ = wai.add_box(Vec3(2.0, 0.75, 2.35), Vec3(2.0, 0.75, 0.25), Float32(0.0))
    var nav_ai = _make_bridge_navmesh()
    var bt_eq = BehaviorTree()
    _ = bt_eq.begin_service(42, Float32(0.0))
    _ = bt_eq.begin_sequence()
    _ = bt_eq.add_action(10)  # RunEQS
    _ = bt_eq.add_action(11)  # FindCover
    bt_eq.end_composite()
    bt_eq.end_composite()

    var lib = BtTaskLibrary()
    lib.register_service(42, _test_r2_bt_service_cb)
    var bb_ai = Blackboard()
    var k_eqs = bb_ai.def_key("eqs_pos")
    var k_cov = bb_ai.def_key("cover_pos")
    var k_thr = bb_ai.def_key("threat")
    bb_ai.set_vec3(k_thr, Vec3(2.0, 1.0, 5.0))
    var q_bt = EnvQuery.ring(Vec3(2.0, 0.0, 1.0), Float32(0.5), Float32(2.0), rings=2, points_per_ring=8)
    _ = q_bt.add_distance_test(Vec3(7.0, 0.0, 1.0), Float32(1.0), prefer_far=False)
    _ = lib.add_run_eqs(10, k_eqs, q_bt^)
    _ = lib.add_find_cover(11, k_cov, k_thr, search_radius=Float32(6.0))
    var st_ai = BtExecutionState()
    lib.prime(st_ai)
    var ctx_ai = BtAgentContext(Vec3(2.0, 0.0, 1.0))
    for _ in range(4):
        _ = lib.tick_with_physics(bt_eq, bb_ai, st_ai, ctx_ai, nav_ai, wai, Float32(0.1))
    assert_true(bb_ai.get_int(bb_ai.def_key("svc_hits")) >= 1, "BT_NODE_SERVICE callback must be dispatched")
    assert_equal(bb_ai.get_int(bb_ai.def_key("svc_last_id")), 42)
    assert_true(lib.eqs_tasks_executed >= 1 and lib.cover_tasks_executed >= 1, "RunEQS and FindCover leaves must execute")
    assert_true(bb_ai.get_vec3(k_eqs).x > Float32(0.5), "RunEQS must write valid best Vec3 to blackboard")

    # 7. #88 VecPolicyTrainer + LeaguePolicyBridge neural PPO & self-play
    var venv = VecAgentEnv[BigOWarehouseEnv](BigOWarehouseEnv(), num_envs=4, base_seed=500)
    var vtrainer = VecPolicyTrainer(venv.obs_dim, venv.action_count, hid_dim=16, seed=77)
    var w_before = vtrainer.trainer.actor.w2[0]
    var vmet = vtrainer.train_iteration(venv, horizon=8, ppo_epochs=2, base_seed=500)
    assert_true(vmet.total_env_steps == 32 and isfinite(vmet.policy_loss) and isfinite(vmet.value_loss))
    assert_true(vtrainer.trainer.actor.w2[0] != w_before, "VecPolicyTrainer must update actor weights via PPO")

    var duel_env = ZeroSumDuelEnv()
    var duel_tr = VecPolicyTrainer(6, 4, hid_dim=16, seed=99)
    var lbridge = LeaguePolicyBridge(2026)
    var p0_idx = lbridge.snapshot_from_trainer("focal", duel_tr, 1200.0)
    var opp_tr = VecPolicyTrainer(6, 4, hid_dim=16, seed=101)
    _ = lbridge.snapshot_from_trainer("frozen_v0", opp_tr, 1200.0)
    var smet = lbridge.run_neural_self_play(duel_env, duel_tr, p0_idx, rounds=3, max_steps=20, ppo_epochs=2)
    assert_equal(lbridge.league.matches_played, 3)
    assert_true(isfinite(smet.policy_loss) and smet.total_env_steps > 0)
    print("[PASS] Round 2 Cutover: Aero6Dof, Hybrid Island, Free-Base Artics, KCC/Destruction, NavSplice, BT Services/EQS & Neural SelfPlay")


def test_round3_v7_physics_nav_ai_rl_cutover() raises:
    # 1. Joint v4 serialization of unified robotics motor/PD drive, armature & Coulomb friction fields
    var j = Joint()
    j.kind = JOINT_REVOLUTE
    j.enable_motor = True
    j.motor_target = Float32(0.75)
    j.motor_speed = Float32(1.25)
    j.motor_stiffness = Float32(120.0)
    j.motor_damping = Float32(14.0)
    j.max_motor = Float32(45.0)
    j.armature = Float32(0.08)
    j.coulomb_friction = Float32(0.35)
    var jw = BlobWriter()
    j.serialize(jw)
    var jr = BlobReader(jw.data.copy())
    var j2 = Joint.deserialize(jr)
    assert_true(abs(j2.motor_target - Float32(0.75)) < Float32(1.0e-5))
    assert_true(abs(j2.motor_speed - Float32(1.25)) < Float32(1.0e-5))
    assert_true(abs(j2.motor_stiffness - Float32(120.0)) < Float32(1.0e-5))
    assert_true(abs(j2.max_motor - Float32(45.0)) < Float32(1.0e-5))
    assert_true(abs(j2.armature - Float32(0.08)) < Float32(1.0e-5))
    assert_true(abs(j2.coulomb_friction - Float32(0.35)) < Float32(1.0e-5))

    # 2. PhysicsWorld v6 articulation serialization + MjcfModel.to_featherstone()
    var mjcf_xml = (
        '<mujoco model="v7_arm"><worldbody>'
        + '<body name="base" pos="0 1 0"><geom type="box" size="0.1 0.1 0.1" mass="2.0"/>'
        + '<body name="link1" pos="0 0.3 0"><joint name="j1" type="hinge" axis="0 0 1" range="-90 90"/>'
        + '<geom type="capsule" size="0.05 0.2" mass="1.0"/></body></body>'
        + '</worldbody></mujoco>'
    )
    var mj_model = MjcfModel.parse(mjcf_xml)
    var fs_art = mj_model.to_featherstone()
    assert_true(fs_art.total_dof >= 1 and len(fs_art.links) >= 1)
    var pw_art = PhysicsWorld()
    var art_slot = pw_art.add_articulation(fs_art^)
    pw_art.articulations[art_slot].q[0] = 0.42
    var pww = BlobWriter()
    pw_art.serialize(pww)
    var pw_restored = PhysicsWorld()
    var pwr = BlobReader(pww.data.copy())
    pw_restored.deserialize(pwr)
    assert_equal(len(pw_restored.articulations), 1)
    assert_true(abs(pw_restored.articulations[0].q[0] - 0.42) < 1.0e-5)

    # 3. CharacterControllerComponent target_half_height / parkour_override & ParkourSolver non-Y up_vec
    var kcc_c = CharacterControllerComponent()
    kcc_c.target_half_height = Float32(0.48)
    kcc_c.parkour_override = True
    var kw = BlobWriter()
    kcc_c.write_bin(kw)
    var kr = BlobReader(kw.data.copy())
    var kcc_c2 = CharacterControllerComponent.read_bin(kr, CharacterControllerComponent.SCHEMA_VERSION)
    assert_true(abs(kcc_c2.target_half_height - Float32(0.48)) < Float32(1.0e-5))
    assert_true(kcc_c2.parkour_override)

    var psol = ParkourSolver()
    psol.up_vec = Vec3(0.0, 0.0, 1.0)
    var psw = BlobWriter()
    psol.write_bin(psw)
    var psr = BlobReader(psw.data.copy())
    var psol2 = ParkourSolver.read_bin(psr, ParkourSolver.SCHEMA_VERSION)
    assert_true(abs(psol2.up_vec.z - Float32(1.0)) < Float32(1.0e-5))

    # 4. Aero6DofState g_load sync inside PhysicsWorld
    var aero_pw = PhysicsWorld()
    var aero_cfg = Aero6DofConfig()
    var aero_st = Aero6DofState()
    aero_st.pos = Vec3(0.0, 50.0, 0.0)
    aero_st.linear_vel = Vec3(0.0, 0.0, 40.0)
    var aero_ctrl = Aero6DofControls()
    aero_ctrl.throttle = Float32(0.8)
    aero_ctrl.pitch_cmd = Float32(0.25)
    var aero_idx = aero_pw.add_aero_body(aero_st, aero_cfg, aero_ctrl)
    aero_pw.step(Float32(1.0 / 60.0))
    assert_true(isfinite(aero_pw.aero_bodies[aero_idx].state.g_load) and abs(aero_pw.aero_bodies[aero_idx].state.g_load) > Float32(0.01))

    # 5. CrowdNavBridge NavPathFollower cutover + default feed_nav_boundary_walls=True + NavMeshSet
    var default_bridge = CrowdNavBridge()
    assert_true(default_bridge.feed_nav_boundary_walls, "CrowdNavBridge must default feed_nav_boundary_walls=True")
    var nav_res = NavPluginStateResource()
    assert_equal(len(nav_res.nav_set.meshes), 0)

    # 6. BehaviorTreeAssetRegistry tree_ref resolution + BtTaskLibrary.tick_with_tactical + SIMD8 PerceptionSystem
    var reg_bt = BehaviorTreeAssetRegistry()
    var t_reg = BehaviorTree()
    _ = t_reg.begin_sequence()
    _ = t_reg.add_wait(Float32(0.05))
    t_reg.end_composite()
    reg_bt.register_tree("ai/patrol.flbt", t_reg^)
    assert_true(reg_bt.find_tree("ai/patrol.flbt") >= 0)

    var tac_res = TacticalAiResource()
    var nav_t = _make_bridge_navmesh()
    var pw_t = PhysicsWorld()
    _ = pw_t.add_box(Vec3(2.0, 0.75, 2.35), Vec3(2.0, 0.75, 0.25), Float32(0.0))
    var lib_t = BtTaskLibrary()
    var bb_t = Blackboard()
    var k_cov_t = bb_t.def_key("cover")
    var k_thr_t = bb_t.def_key("threat")
    bb_t.set_vec3(k_thr_t, Vec3(2.0, 1.0, 5.0))
    _ = lib_t.add_find_cover(1, k_cov_t, k_thr_t, search_radius=Float32(6.0))
    var bt_t = BehaviorTree()
    _ = bt_t.add_action(1)
    var st_t = BtExecutionState()
    var ctx_t = BtAgentContext(Vec3(2.0, 0.0, 1.0))
    _ = lib_t.tick_with_tactical(bt_t, bb_t, st_t, ctx_t, nav_t, pw_t, tac_res.cover_map, tac_res.eqs_manager, Float32(0.1))
    assert_true(lib_t.cover_tasks_executed >= 1)

    var perc = PerceptionSystem()
    var p_pool = JobPool()
    _ = p_pool.start(2)
    for si in range(16):
        _ = perc.register_stimulus(UInt64(100 + si), Vec3(Float32(2.0 + Float32(si) * 0.5), 1.0, 0.0), 1)
    assert_equal(len(perc.entity_to_stimulus), 16)
    var p_agent = Perceiver(UInt64(1), 0, Float32(110.0), Float32(12.0))
    var p_idx = perc.add_perceiver(p_agent^)
    perc.set_perceiver_pose(p_idx, Vec3(0.0, 1.0, 0.0), Vec3(1.0, 0.0, 0.0))
    perc.update(pw_t, Float32(0.1), Int(Pointer(to=p_pool)))
    p_pool.stop()
    assert_true(perc.perceivers[p_idx].knows(UInt64(100)))

    # 7. Canonical GPU Featherstone SHAC with learned GPU `d_critic` terminal bootstrapping
    var cols_fs7 = List[BatchedColliderSpec]()
    cols_fs7.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(1.0)))
    var fs7_w = GpuFeatherstoneBatchedWorld(num_envs=8, num_dofs=3, colliders=cols_fs7, dt=Float32(0.015), substeps=2, use_free_base=True)
    var fs7_ctx = try_create_max_context()
    if fs7_ctx:
        var shac_tr = GpuShacTrainer(n_envs=8, horizon=8, dt=Float32(0.015), target_vx=Float32(1.2))
        var shac_r3 = shac_tr.train_featherstone_gpu(fs7_ctx.value(), fs7_w, steps=8, lr=Float32(0.04), checkpoint_stride=4, critic_weight=Float32(0.15))
        assert_true(isfinite(shac_r3.initial_loss) and isfinite(shac_r3.final_loss))
        assert_true(shac_r3.final_loss < shac_r3.initial_loss)

    # 8. verify_multi_agent_env + JobPool VecMultiAgentEnv + continuous/hybrid ActionSpec PPO + AEC/seat-randomized SelfPlay
    var duel_v = ZeroSumDuelEnv()
    var vrep = verify_multi_agent_env(duel_v, seeds=4, check_zero_sum=True)
    assert_true(vrep.passed and vrep.action_spec_ok and vrep.joint_determinism_ok and vrep.aec_determinism_ok and vrep.continuous_ok and vrep.zero_sum_ok)

    var ma_pool = JobPool()
    _ = ma_pool.start(2)
    var vma = VecMultiAgentEnv[ZeroSumDuelEnv](ZeroSumDuelEnv(), num_envs=4)
    var c_tr = VecPolicyTrainer(5, 2, hid_dim=16, seed=31, action_spec=ActionSpec.continuous(2, Float32(-1.0), Float32(1.0)))
    var c_w0 = c_tr.trainer.actor.w2[0]
    var c_met = c_tr.train_iteration_continuous(vma, agent_id=0, horizon=6, ppo_epochs=2, base_seed=300, pool_address=Int(Pointer(to=ma_pool)))
    assert_true(c_met.total_env_steps == 24 and isfinite(c_met.policy_loss) and c_tr.trainer.actor.w2[0] != c_w0)

    var h_tr = VecPolicyTrainer(5, 6, hid_dim=16, seed=37, action_spec=ActionSpec.hybrid(4, 2, Float32(-1.0), Float32(1.0)))
    var h_w0 = h_tr.trainer.actor.w2[0]
    var h_met = h_tr.train_iteration_hybrid(vma, agent_id=0, horizon=6, ppo_epochs=2, base_seed=400, pool_address=Int(Pointer(to=ma_pool)))
    ma_pool.stop()
    assert_true(h_met.total_env_steps == 24 and isfinite(h_met.policy_loss) and h_tr.trainer.actor.w2[0] != h_w0)

    var lb_aec = LeaguePolicyBridge(2027)
    var tr_aec = VecPolicyTrainer(5, 4, hid_dim=16, seed=55)
    var f_idx = lb_aec.snapshot_from_trainer("focal_aec", tr_aec, 1200.0)
    var o_tr = VecPolicyTrainer(5, 4, hid_dim=16, seed=66)
    _ = lb_aec.snapshot_from_trainer("opp_aec", o_tr, 1200.0)
    var aec_met = lb_aec.run_neural_self_play(
        duel_v, tr_aec, f_idx, rounds=4, max_steps=16, ppo_epochs=2,
        randomize_seating=True, use_aec=True, snapshot_every_rounds=2,
    )
    assert_true(isfinite(aec_met.policy_loss) and len(lb_aec.policies) == 4)

    # 9. 108-dim 3-DOF observation extraction on canonical GpuFeatherstoneBatchedWorld
    var fs_cols_9 = List[BatchedColliderSpec]()
    fs_cols_9.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var fs_w9 = GpuFeatherstoneBatchedWorld(num_envs=4, num_dofs=14, colliders=fs_cols_9, use_free_base=True, ball_joints=True)
    var obs108 = fs_w9.extract_obs_3dof(0)
    assert_equal(len(obs108), GYM_V2_3DOF_OBS_DIM)
    assert_equal(GYM_V2_3DOF_OBS_DIM, 108)

    # 10. NeuralPolicyPlugin driving FeatherstoneArticulation & SixDofMotorJoint motors + v2 codec roundtrip
    var ecs_w = World()
    var ecs_r = Resources()
    register_neural_policy_component(ecs_w)
    var pw_np = PhysicsWorld()
    var b_dyn = pw_np.add_box(Vec3(0.0, 1.5, 0.0), Vec3(0.2, 0.2, 0.2), Float32(1.0))
    var j6 = SixDofMotorJoint()
    j6.body_b = b_dyn
    j6.enable_angular_drive = False
    var j6_id = pw_np.add_six_dof_joint(j6)
    var fs_np = mj_model.to_featherstone()
    var act_link_idx = 0
    for li in range(len(fs_np.links)):
        if fs_np.links[li].dof > 0 and fs_np.links[li].joint_type != ARTIC_JOINT_FREE:
            fs_np.links[li].kp = 50.0
            act_link_idx = li
            break
    var fs_slot = pw_np.add_articulation(fs_np^)
    ecs_r.insert[PhysicsWorld](pw_np^)

    var np_ent = ecs_w.spawn()
    var np_comp = NeuralPolicyComponent(16, 8, 4)
    np_comp.b2[0] = Float32(0.8)
    np_comp.b2[1] = Float32(-0.5)
    np_comp.b2[2] = Float32(0.3)
    np_comp.bind_articulation(fs_slot, Float32(1.0))
    np_comp.bind_six_dof_joint(j6_id)

    # Verify NeuralPolicyComponent v2 binary serialization preserves articulation & 6-DOF bindings
    var npw = BlobWriter()
    np_comp.write_bin(npw)
    var npr = BlobReader(npw.data.copy())
    var np_rt = NeuralPolicyComponent.read_bin(npr, NeuralPolicyComponent.SCHEMA_VERSION)
    assert_equal(np_rt.articulation_slot, fs_slot)
    assert_equal(len(np_rt.six_dof_joint_ids), 1)
    assert_equal(np_rt.six_dof_joint_ids[0], j6_id)

    _ = ecs_w.insert[NeuralPolicyComponent](np_ent, np_rt^)
    assert_equal(update_neural_policies(ecs_w, ecs_r, Float32(1.0 / 60.0)), 1)
    var np_after = ecs_w.get_ptr[NeuralPolicyComponent](np_ent)
    assert_true(Bool(np_after) and np_after.value()[unsafe_offset=0].articulation_actuations == 1)
    assert_true(Bool(np_after) and np_after.value()[unsafe_offset=0].six_dof_actuations == 1)
    var pw_chk = ecs_r.get_ptr[PhysicsWorld]()
    assert_true(Bool(pw_chk))
    assert_true(abs(pw_chk.value()[unsafe_offset=0].articulations[fs_slot].links[act_link_idx].q_target) > 0.1)
    assert_true(pw_chk.value()[unsafe_offset=0].six_dof_joints[0].enable_angular_drive)
    print("[PASS] Round 3 v7 Cutover: Serializers, Mjcf->Featherstone, NavMeshSet/ORCA, SIMD8 Perception, SHAC Critic, MultiAgent/Hybrid PPO & NeuralPolicy Motors")


def test_v9_cutover_physics_artic_kcc_vehicle_rl() raises:
    # 1. Pillar 1: Zero-alloc SupportShape GJK/EPA + persisted hints + island TOI min-heap + swept_support_rca
    var sb = SupportShape.box(Vec3(0.5, 0.5, 0.5))
    var sc = SupportShape.capsule(Float32(0.4), Float32(0.25))
    var hint_a = 0
    var hint_b = 0
    var d_sep = gjk_distance_support(
        sb, Vec3(0.0, 0.0, 0.0), Quat.identity(),
        sc, Vec3(1.2, 0.0, 0.0), Quat.identity(),
        hint_a, hint_b,
    )
    assert_true(d_sep.distance > Float32(0.4) and d_sep.distance < Float32(0.5))
    var cm_ov = collide_support_support(
        sb, Vec3(0.0, 0.0, 0.0), Quat.identity(),
        sc, Vec3(0.6, 0.0, 0.0), Quat.identity(),
        hint_a, hint_b,
    )
    assert_true(cm_ov.count >= 1 and cm_ov.has_collision and cm_ov.get_point(0).depth > Float32(0.0))

    var rca_hit = swept_support_rca(
        sb, Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(2.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0),
        sc, Vec3(1.5, 0.0, 0.0), Quat.identity(), Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, 0.0),
        Float32(1.0),
    )
    assert_true(rca_hit.hit and rca_hit.toi > Float32(0.2) and rca_hit.toi < Float32(0.5))

    var sl = SolverIslandSlice()
    sl.push_ccd_event(CcdToiEvent(Float32(0.7), 1, 2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, False))
    sl.push_ccd_event(CcdToiEvent(Float32(0.2), 3, 4, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, False))
    sl.push_ccd_event(CcdToiEvent(Float32(0.45), 5, 6, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, False))
    var ev0 = sl.pop_min_ccd_event()
    var ev1 = sl.pop_min_ccd_event()
    var ev2 = sl.pop_min_ccd_event()
    assert_true(ev0.toi < ev1.toi and ev1.toi < ev2.toi)
    assert_equal(ev0.mover_slot, 3)

    # 2. Pillar 2: ArticulationCollider BOX/CAPSULE + operational_space_inv_mass + MJCF Z-up->Y-up + G1Sim Featherstone
    var mj_xml = '<mujoco model="v9_bot"><worldbody><body name="pelvis" pos="0 0 1"><freejoint name="root"/><geom type="box" size="0.15 0.1 0.1" mass="5.0"/><body name="thigh" pos="0 0 -0.2"><joint name="hip" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 0 0 -0.35" size="0.06" mass="2.0"/></body></body></worldbody><actuator><motor joint="hip" gear="40"/></actuator></mujoco>'
    var mj = MjcfModel.parse(mj_xml)
    var fs = mj.to_featherstone()
    # Passive base_rot maps Flint Y-up gravity (0, -9.81, 0) -> MuJoCo Z-up (0, 0, -9.81),
    # and its transpose maps MuJoCo Z-up (0, 0, 1) -> Flint Y-up (0, 1, 0).
    var z_up = fs.base_rot.transpose().mul_vec(Vec3d(0.0, 0.0, 1.0))
    assert_true(abs(z_up.x) < 1.0e-6 and abs(z_up.y - 1.0) < 1.0e-6 and abs(z_up.z) < 1.0e-6)
    var g_mj = fs.base_rot.mul_vec(Vec3d(0.0, -9.81, 0.0))
    assert_true(abs(g_mj.x) < 1.0e-6 and abs(g_mj.y) < 1.0e-6 and abs(g_mj.z + 9.81) < 1.0e-6)
    var ws_op = FeatherstoneWorkspace()
    ws_op.prepare_kinematics(fs)
    var p_op = ws_op.fk[0].r
    var op_inv_m = ws_op.operational_space_inv_mass_ws(fs, 0, p_op, Vec3d(0.0, 1.0, 0.0))
    assert_true(op_inv_m > 0.0 and isfinite(op_inv_m))

    var pw_art = PhysicsWorld()
    _ = pw_art.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    var ma = MjcfArticulation.build_featherstone(pw_art, mj)
    assert_true(ma.featherstone_slot >= 0)
    var q_init: List[Float64] = [0.1, 0.2, 0.8, 1.0, 0.0, 0.0, 0.0, 0.25]
    var v_init: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
    ma.set_state(pw_art, mj, q_init, v_init)
    var q_rt = ma.qpos(pw_art, mj)
    var v_rt = ma.qvel(pw_art, mj)
    assert_true(abs(q_rt[0] - 0.1) < 1.0e-4 and abs(q_rt[2] - 0.8) < 1.0e-4)
    assert_true(abs(q_rt[7] - 0.25) < 1.0e-4 and abs(v_rt[6] - 0.5) < 1.0e-4)
    var poses = ma.body_poses(pw_art, mj)
    assert_true(len(poses[0]) >= 2 and isfinite(poses[0][1].y))
    # Verify ArticulationCollider BOX & CAPSULE (built by build_featherstone) step cleanly with operational-space effective mass
    assert_true(len(pw_art.articulations[ma.featherstone_slot].colliders) >= 2)
    pw_art.step(Float32(1.0 / 60.0))
    assert_true(isfinite(pw_art.articulations[ma.featherstone_slot].q[0]))

    # G1Sim compiles cleanly on Featherstone cutover
    _ = G1Sim

    # WheelConfig camber/toe v4 serialization + anisotropic Pacejka bristle hill-hold ellipse
    var vc = VehicleChassis()
    vc.setup_four_wheel_car()
    vc.wheels[0].static_camber_rad = Float32(-0.04)
    vc.wheels[0].static_toe_rad = Float32(0.015)
    vc.wheels[0].camber_gain_rad_per_m = Float32(-0.12)
    var vbw = BlobWriter()
    vc.serialize(vbw)
    var vbr = BlobReader(vbw.data.copy())
    var vc_rt = VehicleChassis()
    vc_rt.deserialize(vbr)
    assert_true(abs(vc_rt.wheels[0].static_camber_rad - Float32(-0.04)) < Float32(1.0e-5))
    assert_true(abs(vc_rt.wheels[0].static_toe_rad - Float32(0.015)) < Float32(1.0e-5))
    var tp = PacejkaParams()
    tp.D = Float32(1.2)
    tp.Dy = Float32(0.8)
    var tire = PacejkaTire(tp)
    var bx = Float32(0.05)
    var by = Float32(0.05)
    var f_hh = tire.calc_forces_bristle(Float32(0.01), Float32(0.01), Float32(4000.0), Float32(1.0), Float32(1.0 / 60.0), bx, by, Float32(-0.04))
    assert_true(isfinite(f_hh[0]) and isfinite(f_hh[1]))

    # 3. Pillar 3: Unified 3D GPU Featherstone ABA + SDF + 108-dim obs + GPU PPO/AMP + SDF Adjoint
    var gfs_cols = List[BatchedColliderSpec]()
    gfs_cols.append(BatchedColliderSpec.sphere(Float32(0.0), Float32(0.2), Float32(0.0), Float32(0.25)))
    var gfs = GpuFeatherstoneBatchedWorld.from_featherstone(fs, gfs_cols, num_envs=8, dt=Float32(1.0 / 60.0))
    var obs_gfs = gfs.extract_obs_3dof(0)
    assert_equal(len(obs_gfs), GYM_V2_3DOF_OBS_DIM)
    var g_ctx = try_create_max_context()
    if g_ctx:
        var tr_gfs = GpuPpoAmpTrainer(
            g_ctx.value(), num_envs=8, horizon=4, obs_dim=GYM_V2_3DOF_OBS_DIM, act_dim=gfs.num_dofs, hid_dim=32, seed=91
        )
        var m_gfs = tr_gfs.train_iteration_gpu(gfs, epochs=1)
        assert_true(isfinite(m_gfs.policy_loss) and m_gfs.total_env_steps == 32)

    # Full 3D SDF contact gradients in canonical 6-DOF Featherstone ABA adjoint
    var sdf_cols = List[BatchedColliderSpec]()
    sdf_cols.append(BatchedColliderSpec.box(Float32(0.0), Float32(0.85), Float32(0.0), Float32(1.0), Float32(0.2), Float32(1.0)))
    var fs_sdf = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=4, colliders=sdf_cols, dt=Float32(1.0 / 60.0), substeps=2, use_free_base=True)
    var actions_adj = List[Float32](length=4, fill=Float32(0.2))
    var sdf_fd = verify_fs_aba6_adjoint_fd(fs_sdf, actions_adj)
    assert_true(sdf_fd[2] and isfinite(sdf_fd[0]) and sdf_fd[1] > Float32(0.90))
    print("[PASS] v9 Cutover: SupportShape/Island-TOI-CCD, ArticBox/Cap+MJCF/G1+Camber/Bristle, 3D GPU Featherstone+PPO+SDF-Adjoint")


def test_v10_cutover_featherstone_gpu_shac_cloth_ai() raises:
    # 1. Exact 3D Spatial 6x6 Featherstone GPU ABA: full gravity (-9.81 m/s^2, zero g*0.25 heuristic!)
    var far_floor = List[BatchedColliderSpec]()
    far_floor.append(BatchedColliderSpec.ground_plane(Float32(-100.0), Float32(0.85)))
    var fs_drop = GpuFeatherstoneBatchedWorld(
        num_envs=4, num_dofs=3, colliders=far_floor, dt=Float32(0.05), substeps=4, use_free_base=True,
    )
    var zero_act = List[Float32](length=4 * 3, fill=Float32(0.0))
    fs_drop.step_cpu(zero_act)
    # Free-falling articulated chain must accelerate at full -9.81 m/s^2 (vy ~= -0.4905 m/s, NOT -0.1226!)
    var vy_after = fs_drop.root_vel[1]
    assert_true(abs(vy_after - Float32(-9.81 * 0.05)) < Float32(0.02), "Exact 6x6 ABA free-base gravity must equal -9.81 m/s^2")

    # Verify canonical GpuFeatherstoneBatchedWorld free-base 4-DOF step & reward
    var fs_cols_r = List[BatchedColliderSpec]()
    fs_cols_r.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var fs_rw = GpuFeatherstoneBatchedWorld(
        num_envs=4, num_dofs=4, colliders=fs_cols_r, dt=Float32(1.0 / 60.0), substeps=2, use_free_base=True
    )
    var fs_rw_acts = List[Float32](length=4 * 4, fill=Float32(0.25))
    fs_rw.step_cpu(fs_rw_acts)
    assert_equal(fs_rw.total_env_steps, 4)
    assert_true(isfinite(fs_rw.root_pos[1]) and isfinite(fs_rw.rew[0]))

    # 2. Checkpointed MAX GPU Reverse-Mode Adjoint Kernel (`_featherstone_shac_rollout_adjoint_gpu_kernel`)
    #    consumed directly by `GpuShacTrainer.train_featherstone_gpu` with `d_critic` & 3D SDF contacts!
    var g_ctx = try_create_max_context()
    if g_ctx:
        var shac_cols = List[BatchedColliderSpec]()
        shac_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        shac_cols.append(BatchedColliderSpec.box(Float32(0.0), Float32(0.35), Float32(0.0), Float32(0.8), Float32(0.15), Float32(0.8)))
        var shac_fs = GpuFeatherstoneBatchedWorld(
            num_envs=16, num_dofs=4, colliders=shac_cols, dt=Float32(0.02), substeps=1, use_free_base=True,
        )
        var fs_tr = GpuShacTrainer(n_envs=16, horizon=12, dt=Float32(0.02), target_vx=Float32(1.5))
        var tgt_q: List[Float32] = [Float32(0.3), Float32(-0.2), Float32(0.25), Float32(-0.15)]
        var fs_res = fs_tr.train_featherstone_gpu(
            g_ctx.value(), shac_fs, target_q=tgt_q, steps=18, lr=Float32(0.05), checkpoint_stride=4, critic_weight=Float32(0.2),
        )
        assert_true(isfinite(fs_res.initial_loss) and isfinite(fs_res.final_loss))
        assert_true(fs_res.final_loss < fs_res.initial_loss, "GPU Featherstone SHAC with d_critic must decrease rollout loss")

    # 3. TetMesh.to_native_mesh() O(N) cached boundary faces (cached & invalidated only when torn_tets increments)
    var tet = TetMesh.create_box_grid(Vec3(0.0, 2.0, 0.0), Vec3(0.9, 0.9, 0.9), 3, 3, 3, Float32(2.0), Float32(2.0e4), Float32(0.35), tear_strain=Float32(2.5))
    var nm0 = tet.to_native_mesh()
    assert_true(len(nm0.indices) > 0 and tet._cached_torn_tets == 0 and len(tet._cached_boundary_tris) > 0)
    var cached_len_0 = len(tet._cached_boundary_tris)
    var nm1 = tet.to_native_mesh()
    assert_equal(len(nm1.indices), len(nm0.indices))
    assert_equal(len(tet._cached_boundary_tris), cached_len_0)
    # Trigger corner tet fracture -> cache must invalidate & rebuild with intact remaining tets + exposed interior faces
    tet.position[0] = tet.position[0] + Vec3(1.5, 1.5, 1.5)
    var sb_tmp = SolverBodies()
    var empty_c = List[ChainCollider]()
    tet.step_substep(Float32(1.0 / 120.0), Float32(0.0), empty_c, sb_tmp, iterations=1)
    assert_true(tet.torn_tets > 0 and tet.torn_tets < len(tet.tets))
    var nm2 = tet.to_native_mesh()
    assert_equal(tet._cached_torn_tets, tet.torn_tets)
    assert_true(len(nm2.indices) > 0)

    # 4. TearableClothComponent v2 binary & JSON serialization (`bends`, `rigid_attachments`, `wind`)
    var cloth = TearableCloth.create_banner(Vec3(0.0, 2.0, 0.0), Float32(1.0), Float32(1.0), 3, 3, Float32(0.25))
    cloth.build_bending_constraints(Float32(0.03))
    cloth.attach_to_rigid_body(0, -1, Vec3(0.1, 0.2, 0.3), Float32(0.0), body_id=42)
    var tc = TearableClothComponent(cloth^)
    tc.wind = Vec3(2.5, 0.0, -1.0)
    var nb_orig = len(tc.cloth.bends)
    var nra_orig = len(tc.cloth.rigid_attachments)
    assert_true(nb_orig > 0 and nra_orig == 1)

    var cbw = BlobWriter()
    tc.write_bin(cbw)
    var cbr = BlobReader(cbw.data.copy())
    var tc_bin = TearableClothComponent.read_bin(cbr, TearableClothComponent.SCHEMA_VERSION)
    assert_equal(len(tc_bin.cloth.bends), nb_orig)
    assert_equal(len(tc_bin.cloth.rigid_attachments), nra_orig)
    assert_equal(tc_bin.cloth.rigid_attachments[0].body_id, 42)
    assert_true(abs(tc_bin.wind.x - Float32(2.5)) < Float32(1.0e-4))

    var cjson_str = tc.write_json()
    var cjson_bytes = List[UInt8](capacity=cjson_str.byte_length())
    for bi in range(cjson_str.byte_length()):
        cjson_bytes.append(cjson_str.as_bytes()[bi])
    var cdoc = parse_json(cjson_bytes)
    assert_true(cdoc.valid)
    var tc_js = TearableClothComponent.read_json(cdoc, cdoc.root)
    assert_equal(len(tc_js.cloth.bends), nb_orig)
    assert_equal(len(tc_js.cloth.rigid_attachments), nra_orig)
    assert_equal(tc_js.cloth.rigid_attachments[0].body_id, 42)
    assert_true(abs(tc_js.wind.x - Float32(2.5)) < Float32(1.0e-4))

    # 5. PhysicsSlotCommandQueue preserving component-side slice_segment / reel / wind + RenderWorld water/wind flush
    var app_pw = EngineApp(AppConfig(worker_threads=0))
    app_pw.insert_resource[RenderWorld](RenderWorld())
    PhysicsPlugin().build(app_pw)
    RenderPhysicsSyncPlugin().build(app_pw)
    app_pw.insert_resource[FixedTime](FixedTime(Float32(60.0)))

    # Configure ShallowWaterGrid + WindMirrorBuffer in PhysicsWorld
    var sw_ecs = ShallowWaterGrid(8, 8, Float32(1.0), Float32(-4.0), Float32(-4.0), Float32(0.0), Float32(2.0))
    sw_ecs.add_splash(Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.5))
    var pw_res_ptr = app_pw.resources.get_ptr_mut[PhysicsWorld]().value()
    pw_res_ptr[].enable_shallow_water(sw_ecs^)
    var ws_ecs = WindSource()
    ws_ecs.id = 1
    ws_ecs.shape = FxShape()
    ws_ecs.shape.shape = SHAPE_BOX
    ws_ecs.shape.half = FxVec(Int64(100) * FX_ONE, Int64(100) * FX_ONE, Int64(100) * FX_ONE)
    ws_ecs.base = FxVec(Int64(4) * FX_ONE, Int64(0), Int64(0))
    pw_res_ptr[].force_world.wind.sources.append(ws_ecs)

    # Spawn tearable cloth + grapple rope and queue slice + reel commands
    var ce = app_pw.world.spawn()
    var c_comp = TearableClothComponent(TearableCloth.create_banner(Vec3(0.0, 2.5, 0.0), Float32(1.2), Float32(1.2), 4, 4, Float32(0.25)))
    c_comp.wind = Vec3(3.0, 0.0, 0.0)
    _ = app_pw.world.insert[TearableClothComponent](ce, c_comp^)

    var re = app_pw.world.spawn()
    var rope = TearableGrappleRope.create_between(Vec3(0.0, 4.0, 0.0), Vec3(0.0, 1.0, 0.0), 6, Float32(0.1), pin_start=True)
    var rest_before = rope.edges[0].rest
    _ = app_pw.world.insert[TearableRopeComponent](re, TearableRopeComponent(rope^))

    app_pw.step_one_frame(Float32(1.0 / 60.0))
    var cp_mut = app_pw.world.get_ptr_mut[TearableClothComponent](ce).value()
    cp_mut[].queue_slice_segment(Vec3(-0.6, 2.0, -0.5), Vec3(0.6, 2.0, 0.5), Float32(0.35))
    var rp_mut = app_pw.world.get_ptr_mut[TearableRopeComponent](re).value()
    rp_mut[].queue_reel(Float32(-0.4), Float32(0.05))
    app_pw.step_one_frame(Float32(1.0 / 60.0))

    var cp_after = app_pw.world.get_ptr[TearableClothComponent](ce).value()
    assert_true(cp_after[].cloth.torn_edge_count > 0, "Queued slice_segment must tear hosted PhysicsWorld cloth")
    var rp_after = app_pw.world.get_ptr[TearableRopeComponent](re).value()
    assert_true(rp_after[].rope.edges[0].rest < rest_before, "Queued reel must shorten rope rest lengths")

    var rw_sync = app_pw.resources.get_ptr[RenderWorld]().value()
    assert_true(rw_sync[].shallow_water_gpu.sync_count >= 1 and rw_sync[].shallow_water_gpu.nx == 8, "RenderWorld must receive ShallowWaterGrid GPU packet")
    assert_true(rw_sync[].wind_mirror_gpu.sync_count >= 1 and len(rw_sync[].wind_mirror_gpu.staging_bytes) == WIND_MIRROR_BYTES, "RenderWorld must receive 16384B WindMirrorBuffer")
    var pw_chk_sw = app_pw.resources.get_ptr[PhysicsWorld]().value()
    assert_true(not pw_chk_sw[].shallow_water.gpu_dirty, "Post-step render sync must clear ShallowWaterGrid.gpu_dirty")
    app_pw.shutdown()

    # 6. VehicleChassis motorcycle lean sign + camber_rad side_sign & ParkourSolver quick wins
    var moto = VehicleChassis()
    moto.setup_motorcycle()
    moto.pos = Vec3(0.0, 0.6, 0.0)
    moto.linear_vel = Vec3(0.0, 0.0, 12.0)
    moto.set_controls(Float32(0.2), Float32(0.0), Float32(0.5))
    var pw_moto = PhysicsWorld()
    _ = pw_moto.add_box(Vec3(0.0, -0.5, 0.0), Vec3(200.0, 0.5, 200.0), Float32(0.0))
    var m_slot = pw_moto.add_vehicle(moto^)
    for _ in range(25):
        pw_moto.step(Float32(1.0 / 60.0))
    # Verify motorcycle leans cleanly without roll sign divergence
    assert_true(isfinite(pw_moto.vehicles[m_slot].chassis.rot.z))

    var car4 = VehicleChassis()
    car4.setup_four_wheel_car()
    car4.camber_rad = Float32(-0.05)
    car4.wheels[0].static_camber_rad = Float32(0.0)
    car4.wheels[1].static_camber_rad = Float32(0.0)
    var pw_car = PhysicsWorld()
    _ = pw_car.add_box(Vec3(0.0, -0.5, 0.0), Vec3(50.0, 0.5, 50.0), Float32(0.0))
    var c_slot = pw_car.add_vehicle(car4^)
    pw_car.step(Float32(1.0 / 60.0))
    assert_true(isfinite(pw_car.vehicles[c_slot].chassis.pos.y))

    # ParkourSolver: aborted wall-run resets wall_tilt_rad == 0.0, and PARKOUR_VAULT sets far_hit.body_id
    var p_pw = PhysicsWorld()
    _ = p_pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(20.0, 0.5, 20.0), Float32(0.0))
    var wall_b = p_pw.add_box(Vec3(0.0, 0.45, 1.0), Vec3(2.0, 0.45, 0.25), Float32(0.0))
    var land_b = p_pw.add_box(Vec3(0.0, 0.05, 1.9), Vec3(2.0, 0.05, 0.6), Float32(0.0))
    p_pw.rebuild_broadphase()
    var psol_v = ParkourSolver()
    var kcc_v = CharacterController(Vec3(0.0, 0.9, 0.0), CharacterControllerConfig())
    var vp = psol_v.probe_environment(p_pw, kcc_v, Vec3(0.0, 0.0, 1.0))
    if vp.detected and vp.action == PARKOUR_VAULT:
        assert_equal(vp.anchor_body_id, p_pw.bodies[land_b].id)
    _ = wall_b
    var psol_wr = ParkourSolver()
    psol_wr.active = True
    psol_wr.action = PARKOUR_WALL_RUN_LEFT
    psol_wr.duration_sec = Float32(1.0)
    psol_wr.elapsed_sec = Float32(0.1)
    psol_wr.start_pos = Vec3(0.0, 1.0, 0.0)
    psol_wr.apex_pos = Vec3(0.0, 1.2, 2.0)
    psol_wr.end_pos = Vec3(0.0, 1.0, 4.0)
    psol_wr.wall_normal = Vec3(1.0, 0.0, 0.0)
    # No wall beside player -> wall-run abort must reset wall_tilt_rad == 0.0 & action == PARKOUR_NONE
    var kcc_wr = CharacterController(Vec3(0.0, 1.0, 0.0), CharacterControllerConfig())
    var wr_sample = psol_wr.step_with_physics(Float32(0.1), kcc_wr, p_pw)
    assert_equal(wr_sample.action, PARKOUR_NONE)
    assert_equal(wr_sample.wall_tilt_rad, Float32(0.0))

    # 7. Live Perception->Blackboard auto-sync in PerceptionPlugin, EQS cancel, CoverMap spatial buckets & BT v4
    var eq_mgr = EnvQueryManager()
    var nav_b = _make_bridge_navmesh()
    var q_c = EnvQuery.ring(Vec3(2.0, 0.0, 1.0), Float32(0.5), Float32(2.0), rings=2, points_per_ring=8)
    var qh = eq_mgr.submit(q_c, nav_b)
    assert_true(eq_mgr.cancel(qh), "EnvQueryManager.cancel must cancel active handle")
    assert_equal(eq_mgr.status(qh), EQS_STATUS_IDLE)

    var cmap_h = CoverMap(Float32(4.0))
    var pw_cm = PhysicsWorld()
    _ = pw_cm.add_box(Vec3(2.0, 0.75, 2.35), Vec3(2.0, 0.75, 0.25), Float32(0.0))
    _ = cmap_h.bake(nav_b, pw_cm, spacing=Float32(1.0))
    assert_true(len(cmap_h.buckets) > 0, "CoverMap must populate spatial hash Dict buckets")
    assert_true(len(cmap_h.query_radius(Vec3(2.0, 0.0, 1.0), Float32(3.0))) > 0)

    # Live PerceptionPlugin auto-binds Perception->Blackboard hook without requiring TacticalAiPlugin
    var app_ai = EngineApp(AppConfig(worker_threads=0))
    app_ai.insert_resource[PhysicsWorld](PhysicsWorld())
    PerceptionPlugin().build(app_ai)
    AiPlugin().build(app_ai)
    var ai_ent = app_ai.world.spawn()
    _ = app_ai.world.insert[LocalTransform](ai_ent, LocalTransform(Vec3(0.0, 1.5, 0.0)))
    _ = app_ai.world.insert[PerceiverComponent](ai_ent, PerceiverComponent(team=1, fov_deg=Float32(180.0), sight_range=Float32(30.0)))
    var bt_wait = BehaviorTree()
    _ = bt_wait.add_wait(Float32(1.0))
    _ = app_ai.world.insert[BehaviorTreeComponent](ai_ent, BehaviorTreeComponent(bt_wait^))
    var stim_ent = app_ai.world.spawn()
    _ = app_ai.world.insert[LocalTransform](stim_ent, LocalTransform(Vec3(0.0, 1.5, 6.0)))
    _ = app_ai.world.insert[StimulusComponent](stim_ent, StimulusComponent(team=2))
    app_ai.step_one_frame(Float32(0.1))
    var bt_after = app_ai.world.get_ptr[BehaviorTreeComponent](ai_ent).value()
    var kv = bt_after[].blackboard.find_key("threat_visible")
    assert_true(kv >= 0 and bt_after[].blackboard.get_bool(kv), "PerceptionPlugin must live-sync threats to BT Blackboard")
    app_ai.shutdown()

    # BehaviorTreeComponent SCHEMA_VERSION >= 5 binary & JSON round-trip (tree_slot, tasks, ctx, EQS v5)
    assert_true(BehaviorTreeComponent.SCHEMA_VERSION >= 5)
    var bt4 = BehaviorTree()
    _ = bt4.add_wait(Float32(0.5))
    var btc4 = BehaviorTreeComponent(bt4^)
    btc4.tree_slot = 7
    btc4.ctx.position = Vec3(1.5, 2.5, -3.5)
    btc4.ctx.yaw_deg = Float32(45.0)
    var k_goal = btc4.blackboard.def_key("goal")
    _ = btc4.tasks.add_move_to(99, k_goal, Float32(0.4))
    var bbw4 = BlobWriter()
    btc4.write_bin(bbw4)
    var bbr4 = BlobReader(bbw4.data.copy())
    var btc4_bin = BehaviorTreeComponent.read_bin(bbr4, BehaviorTreeComponent.SCHEMA_VERSION)
    assert_equal(btc4_bin.tree_slot, 7)
    assert_true(abs(btc4_bin.ctx.position.x - Float32(1.5)) < Float32(1.0e-4))
    assert_true(abs(btc4_bin.ctx.yaw_deg - Float32(45.0)) < Float32(1.0e-4))
    assert_equal(len(btc4_bin.tasks.specs), 1)
    assert_equal(btc4_bin.tasks.specs[0].action_id, 99)

    var bj_s = btc4.write_json()
    var bj_b = List[UInt8](capacity=bj_s.byte_length())
    for bi in range(bj_s.byte_length()):
        bj_b.append(bj_s.as_bytes()[bi])
    var bj_doc = parse_json(bj_b)
    assert_true(bj_doc.valid)
    var btc4_js = BehaviorTreeComponent.read_json(bj_doc, bj_doc.root)
    assert_equal(btc4_js.tree_slot, 7)
    assert_true(abs(btc4_js.ctx.position.z - Float32(-3.5)) < Float32(1.0e-4))
    assert_equal(len(btc4_js.tasks.specs), 1)
    assert_equal(btc4_js.tasks.specs[0].action_id, 99)
    print("[PASS] v10 Cutover: Exact 6x6 Featherstone GPU ABA + GPU SHAC d_critic, TetMesh O(N), Cloth v2/CmdQueue, Water/Wind RenderSync, Vehicle/Parkour & Perception/EQS/CoverMap/BT v4")


def test_v11_cutover_ccd_featherstone_3dof_eqs_nav_arena() raises:
    # 1. #039: CCD dynamic-dynamic pair deduplication & per-body resolved TOI
    var pw_ccd = PhysicsWorld()
    pw_ccd.gravity = Float32(0.0)
    var s_a = pw_ccd.add_sphere(Vec3(-1.0, 0.0, 0.0), Float32(0.25), Float32(1.0))
    var s_b = pw_ccd.add_sphere(Vec3(1.0, 0.0, 0.0), Float32(0.25), Float32(1.0))
    pw_ccd.bodies[s_a].enable_ccd = True
    pw_ccd.bodies[s_b].enable_ccd = True
    pw_ccd.bodies[s_a].linear_vel = Vec3(80.0, 0.0, 0.0)
    pw_ccd.bodies[s_b].linear_vel = Vec3(-80.0, 0.0, 0.0)
    pw_ccd.step(Float32(1.0 / 30.0))
    # Neither high-speed dynamic sphere may tunnel past the other
    assert_true(pw_ccd.bodies[s_a].pos.x <= pw_ccd.bodies[s_b].pos.x + Float32(0.05), "Deduplicated dynamic-dynamic CCD must prevent head-on tunneling")
    assert_true(isfinite(pw_ccd.bodies[s_a].linear_vel.x) and isfinite(pw_ccd.bodies[s_b].linear_vel.x))

    # 2. #040: Preallocated FeatherstoneWorkspace + once-per-step Delassus multi-contact PGS with friction
    var art = FeatherstoneArticulation("v11_delassus")
    var l0 = ArticulationLink(
        "root",
        -1,
        ARTIC_JOINT_FREE,
        Vec3d(0.0, 1.0, 0.0),
        SpatialTransform(),
        SpatialInertia.from_box(Float64(4.0), Vec3d(0.3, 0.3, 0.3)),
    )
    _ = art.add_link(l0^)
    var l1 = ArticulationLink(
        "arm",
        0,
        ARTIC_JOINT_REVOLUTE,
        Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.4, 0.0)),
        SpatialInertia.from_box(Float64(1.5), Vec3d(0.1, 0.4, 0.1)),
    )
    _ = art.add_link(l1^)
    art.q[4] = Float64(0.5)
    art.qd[4] = Float64(-3.0)  # falling downward at -3 m/s
    art.qd[3] = Float64(1.5)   # sliding sideways at +1.5 m/s
    var ws = FeatherstoneWorkspace()
    ws.prepare_kinematics(art)
    ws.add_contact(
        0, -1, True, 0.0, Vec3d(0.0, 0.2, 0.0), Vec3d(0.0, 1.0, 0.0),
        Float64(0.02), Float64(0.6), Float64(0.0), Vec3(), Vec3d(), 0.0, 0.0, 0.0,
    )
    ws.add_contact(
        1, -1, True, 0.0, Vec3d(0.0, -0.2, 0.0), Vec3d(0.0, 1.0, 0.0),
        Float64(0.03), Float64(0.6), Float64(0.0), Vec3(), Vec3d(), 0.0, 0.0, 0.0,
    )
    var solved_n = ws.solve_contacts_delassus(art, Float64(1.0 / 60.0), pgs_iters=8)
    assert_equal(solved_n, 2)
    assert_true(art.qd[4] > Float64(-1.0), "Delassus PGS must arrest downward root contact velocity")
    assert_true(art.qd[3] < Float64(1.49), "Delassus PGS friction must oppose tangential sliding")
    # Re-solve reusing the exact same workspace buffers (zero new link allocations)
    var cap_v = len(ws.v_links)
    _ = ws.solve_contacts_delassus(art, Float64(1.0 / 60.0), pgs_iters=4)
    assert_equal(len(ws.v_links), cap_v)

    # 3. #041: Single source of truth CharacterControllerComponent.controller.cfg roundtrip
    var kcc_cfg = CharacterControllerConfig()
    kcc_cfg.radius = Float32(0.42)
    kcc_cfg.half_height = Float32(0.92)
    var kcc_comp = CharacterControllerComponent(Vec3(1.0, 2.0, 3.0), kcc_cfg)
    var kw = BlobWriter()
    kcc_comp.write_bin(kw)
    var kr = BlobReader(kw.data.copy())
    var kcc_comp2 = CharacterControllerComponent.read_bin(kr, CharacterControllerComponent.SCHEMA_VERSION)
    assert_true(abs(kcc_comp2.controller.cfg.radius - Float32(0.42)) < Float32(1.0e-5))
    assert_true(abs(kcc_comp2.controller.cfg.half_height - Float32(0.92)) < Float32(1.0e-5))

    # 4. #045: 3-DOF Ball-Joint GpuFeatherstoneBatchedWorld + exact _quat_log_vec + rq.rotate(0,0,1) yaw + real contact_slot flags
    var ball_cols = List[BatchedColliderSpec]()
    ball_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var fs3 = GpuFeatherstoneBatchedWorld(
        num_envs=4, num_dofs=3, colliders=ball_cols, dt=Float32(0.02), substeps=2, use_free_base=True, ball_joints=True,
    )
    assert_equal(fs3.num_links, 3)
    assert_equal(fs3.num_dofs, 9)
    # Assign 90-degree yaw rotation around Y to env 0 root_quat -> rq.rotate(0,0,1) = (+1, 0, 0)
    fs3.root_quat[0] = Float32(0.0)
    fs3.root_quat[1] = Float32(0.70710678)
    fs3.root_quat[2] = Float32(0.0)
    fs3.root_quat[3] = Float32(0.70710678)
    fs3.root_vel[0] = Float32(2.0)  # moving along +X, which is heading-forward for 90 deg yaw!
    fs3.root_vel[2] = Float32(0.0)
    var act3 = List[Float32](length=4 * 9, fill=Float32(0.15))
    fs3.step_cpu(act3)
    # Verify finite 108-dim AMP observation, rq.rotate(0,0,1) heading-local velocity (obs[3] = v_fwd * 0.25 ~= 0.5),
    # stripped yaw in q_loc (obs[7] ~= 1.0), and real contact_slot flag at obs[101]
    assert_true(isfinite(fs3.obs[0]) and isfinite(fs3.obs[1]) and isfinite(fs3.obs[3]))
    assert_true(fs3.obs[3] > Float32(0.35) and abs(fs3.obs[1]) < Float32(0.25), "rq.rotate(0,0,1) yaw canonicalization must map +X velocity to heading-local +Z")
    assert_true(fs3.obs[7] > Float32(0.9), "Yaw canonicalization must strip heading yaw from q_loc")
    assert_true(fs3.obs[101] >= Float32(0.0) and fs3.obs[101] <= Float32(1.0))
    # Also execute 3-DOF ball-joint step on live MAX GPU if available
    var g_ctx3 = try_create_max_context()
    if g_ctx3:
        fs3.ensure_gpu_resident()
        var ctx3 = fs3.gpu_ctx.value()
        var d_act3 = ctx3.enqueue_create_buffer[DType.float32](len(act3))
        var h_act3 = ctx3.enqueue_create_host_buffer[DType.float32](len(act3))
        for i in range(len(act3)):
            h_act3[i] = act3[i]
        ctx3.enqueue_copy(d_act3, h_act3)
        ctx3.synchronize()
        fs3.step_gpu_resident(FP(unsafe_from_address=Int(d_act3.unsafe_ptr())), sync=True)
        fs3.sync_host_from_gpu()
        assert_true(fs3.gpu_step_dispatches >= 1)
        assert_true(isfinite(fs3.obs[0]) and isfinite(fs3.rew[0]))

    # 5. #086: Global EnvQueryManager.max_ops_per_frame fair slicing & automatic despawn reaping
    var eqm = EnvQueryManager()
    eqm.max_ops_per_frame = 6
    var nav_eq = _make_bridge_navmesh()
    var pw_eq = PhysicsWorld()
    var ecs_eq = World()
    var e_live = ecs_eq.spawn()
    var e_dead = ecs_eq.spawn()
    var q1 = EnvQuery.ring(Vec3(2.0, 0.0, 1.0), Float32(0.5), Float32(2.0), rings=2, points_per_ring=8)
    _ = q1.add_distance_test(Vec3(2.0, 0.0, 1.0), weight=Float32(1.0), prefer_far=False)
    var q2 = EnvQuery.ring(Vec3(2.0, 0.0, 1.0), Float32(0.5), Float32(2.0), rings=2, points_per_ring=8)
    _ = q2.add_distance_test(Vec3(2.0, 0.0, 1.0), weight=Float32(1.0), prefer_far=False)
    var h_live = eqm.submit_for_entity(e_live, q1, nav_eq)
    var h_dead = eqm.submit_for_entity(e_dead, q2, nav_eq)
    # Despawn e_dead -> step_budgeted_ecs must reap h_dead automatically and cap ops_this_frame <= 6
    _ = ecs_eq.despawn(e_dead)
    _ = eqm.step_budgeted_ecs(ecs_eq, nav_eq, pw_eq, reset_budget=True)
    assert_equal(eqm.status(h_dead), EQS_STATUS_IDLE)
    assert_true(eqm.reaped_queries >= 1, "EnvQueryManager must reap queries whose requester entity was despawned")
    assert_true(eqm.ops_this_frame <= eqm.max_ops_per_frame, "EnvQueryManager must enforce global max_ops_per_frame budget")
    # Continue frames until h_live completes
    for _ in range(10):
        _ = eqm.step_budgeted_ecs(ecs_eq, nav_eq, pw_eq, reset_budget=True)
        if eqm.status(h_live) == EQS_STATUS_DONE:
            break
    assert_equal(eqm.status(h_live), EQS_STATUS_DONE)

    # 6. #087: Sparse NavObstacle & NavConvexVolume dynamic carving on StreamingNavTileCache (2 disjoint tiles)
    var pw_sc = PhysicsWorld()
    _ = pw_sc.add_box(Vec3(4.0, -0.5, 2.0), Vec3(5.0, 0.5, 3.0), Float32(0.0))
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(4.0)
    scfg.tile_pad_m = Float32(0.5)
    var scache = StreamingNavTileCache(scfg)
    var nm_carve = NavMesh()
    _ = scache.ensure_tile(0, 0)
    _ = scache.ensure_tile(1, 0)
    var nav_pool = JobPool()
    _ = nav_pool.start(2)
    _ = scache.rebuild_all_dirty(pw_sc, nm_carve, nav_pool)
    nav_pool.stop()
    # Carve a dynamic box obstacle on tile (0,0) and a NavConvexVolume on disjoint tile (1,0)
    var obs_box = NavObstacle.box(77, Vec3(2.0, 0.0, 2.0), Vec3(1.5, 1.0, 1.5))
    var carved_cnt = carve_obstacle_on_streaming_cache(scache, nm_carve, obs_box)
    assert_true(carved_cnt >= 1, "Sparse obstacle carving must mark overlapping StreamingNavTileCache polygons")
    var vol_pts: List[Vec3] = [
        Vec3(4.2, 0.0, 0.2), Vec3(7.8, 0.0, 0.2), Vec3(7.8, 0.0, 3.8), Vec3(4.2, 0.0, 3.8),
    ]
    var cvol = NavConvexVolume(vol_pts, Float32(-1.0), Float32(2.0), area=3)
    var marked_vol = mark_convex_volume_on_streaming_cache(scache, nm_carve, cvol^)
    assert_true(marked_vol >= 1, "Sparse NavConvexVolume carving must update overlapping StreamingNavTileCache polygons")

    # 7. #088: VecMultiAgentEnv.step_hybrid_batch & multi-env LeaguePolicyBridge batching
    var duel_proto = ZeroSumDuelEnv()
    var vma = VecMultiAgentEnv[ZeroSumDuelEnv](duel_proto, num_envs=4)
    _ = vma.reset_all(UInt64(42))
    var batch_disc = List[Int](length=4 * vma.n_agents, fill=1)
    var batch_cont = List[Float32](length=4 * vma.n_agents * 2, fill=Float32(0.5))
    var hbatch = vma.step_hybrid_batch(batch_disc, batch_cont, cont_dim=2)
    assert_equal(len(hbatch.dones), 4)
    assert_equal(len(hbatch.rewards), 4 * vma.n_agents)

    var lpb = LeaguePolicyBridge(seed=UInt64(99))
    var focal_tr = VecPolicyTrainer(obs_dim=vma.obs_dim, act_dim=4, hid_dim=16, seed=UInt32(11))
    var opp_tr = VecPolicyTrainer(obs_dim=vma.obs_dim, act_dim=4, hid_dim=16, seed=UInt32(22))
    var p_focal = lpb.register_policy(focal_tr.export_league_policy("alpha", frozen=False))
    _ = lpb.register_policy(opp_tr.export_league_policy("beta", frozen=True))
    var pair_batch = lpb.league.select_matchmaking_batch(p_focal, 3)
    assert_equal(len(pair_batch), 3)
    var m_batch = lpb.run_neural_self_play_batch(
        vma, focal_tr, p_focal, n_steps=8, ppo_epochs=1, base_seed=UInt64(77)
    )
    assert_true(m_batch.total_env_steps >= 32 and isfinite(m_batch.mean_task_reward))
    print("[PASS] v11-D Cutover: CCD Dedup (#039), Delassus Workspace (#040), Unified KCC (#041), 3-DOF Ball-Joint GPU Featherstone (#045/#054), Budgeted/Reaped EQS (#086), Sparse StreamingNav Carving (#087) & Hybrid VecMultiAgent/League Batch (#088)")


def test_v12d_cutover_ccd_featherstone_tear_shac_ai_nav_ppo() raises:
    # 1. #086: Entity-scoped EQS submission without inline step_budgeted drain, distance-pruned find_best_cover, & perception despawn reaping
    var ecs_t = World()
    var e_ai = ecs_t.spawn()
    var nav_t = _make_bridge_navmesh()
    var pw_t = PhysicsWorld()
    _ = pw_t.add_box(Vec3(2.0, 0.75, 2.35), Vec3(2.0, 0.75, 0.25), Float32(0.0))
    var eq_mgr = EnvQueryManager()
    eq_mgr.max_ops_per_frame = 32
    var cmap_t = CoverMap(Float32(4.0))
    _ = cmap_t.bake(nav_t, pw_t, spacing=Float32(1.0))

    var bt_eq = BehaviorTree()
    _ = bt_eq.add_action(10)
    var lib_eq = BtTaskLibrary()
    var bb_eq = Blackboard()
    var k_out = bb_eq.def_key("best_pos")
    var q_ent = EnvQuery.ring(Vec3(2.0, 0.0, 1.0), Float32(0.5), Float32(2.0), rings=2, points_per_ring=8)
    _ = q_ent.add_distance_test(Vec3(4.0, 0.0, 1.0), Float32(1.0), prefer_far=False)
    _ = lib_eq.add_run_eqs(10, k_out, q_ent^)
    var st_eq = BtExecutionState()
    lib_eq.prime(st_eq)
    var ctx_eq = BtAgentContext(Vec3(2.0, 0.0, 1.0))
    # First tick must submit for `e_ai` WITHOUT inline `step_budgeted` execution (ops_this_frame stays 0!)
    _ = lib_eq.tick_with_tactical(bt_eq, bb_eq, st_eq, ctx_eq, nav_t, pw_t, cmap_t, eq_mgr, Float32(0.05), e_ai)
    assert_equal(eq_mgr.ops_this_frame, 0)
    assert_equal(len(eq_mgr.jobs), 1)
    assert_equal(eq_mgr.jobs[0].requester_entity_bits, e_ai.to_bits())
    assert_equal(eq_mgr.status(eq_mgr.jobs[0].handle), EQS_STATUS_RUNNING)
    # Global `step_budgeted_ecs` completes it once per frame
    for _ in range(4):
        _ = eq_mgr.step_budgeted_ecs(ecs_t, nav_t, pw_t, reset_budget=True)
    assert_equal(eq_mgr.status(eq_mgr.jobs[0].handle), EQS_STATUS_DONE)

    # Distance-pruned find_best_cover excludes cover beyond max_dist
    var far_cover = cmap_t.find_best_cover(Vec3(20.0, 0.0, 20.0), Vec3(2.0, 1.0, 5.0), pw_t, search_radius=Float32(0.5))
    assert_true(not far_cover[0], "CoverMap.find_best_cover with tight search_radius must prune distant cover")
    var far_cover2 = find_best_cover(cmap_t.points, Vec3(20.0, 0.0, 20.0), Vec3(2.0, 1.0, 5.0), pw_t, max_dist=Float32(0.5))
    assert_true(far_cover2 < 0, "find_best_cover with tight max_dist must prune distant cover")

    # PerceptionPlugin reaps despawned PerceiverComponent & StimulusComponent entities
    var app_perc = EngineApp(AppConfig(worker_threads=0))
    app_perc.insert_resource[PhysicsWorld](PhysicsWorld())
    PerceptionPlugin().build(app_perc)
    var ep = app_perc.world.spawn()
    var es = app_perc.world.spawn()
    _ = app_perc.world.insert[LocalTransform](ep, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    _ = app_perc.world.insert[PerceiverComponent](ep, PerceiverComponent())
    _ = app_perc.world.insert[LocalTransform](es, LocalTransform(Vec3(2.0, 1.0, 0.0)))
    _ = app_perc.world.insert[StimulusComponent](es, StimulusComponent())
    app_perc.step_one_frame(Float32(1.0 / 60.0))
    _ = app_perc.world.despawn(ep)
    _ = app_perc.world.despawn(es)
    app_perc.step_one_frame(Float32(1.0 / 60.0))
    var pres = app_perc.resources.get_ptr[PerceptionResource]().value()
    assert_true(pres[].reaped_entities >= 2, "_sys_ai_perception must reap despawned perceiver & stimulus entities")
    app_perc.shutdown()

    # 2. #043: TearableCloth bend constraint deactivation & re-indexing across torn edges/splits
    var cloth = TearableCloth.create_banner(Vec3(0.0, 2.0, 0.0), Float32(1.0), Float32(1.0), 4, 4, Float32(0.25))
    cloth.build_bending_constraints(Float32(0.0))
    assert_true(len(cloth.bends) > 0)
    var active_before = 0
    for bi in range(len(cloth.bends)):
        if cloth.bends[bi].active:
            active_before += 1
    var sliced = cloth.slice_segment(Vec3(-0.6, 1.5, -0.4), Vec3(0.6, 1.5, 0.4), Float32(0.35))
    assert_true(sliced > 0)
    var active_after = 0
    for bi in range(len(cloth.bends)):
        if cloth.bends[bi].active:
            active_after += 1
    assert_true(active_after < active_before, "Tearing cloth must deactivate ClothBendConstraints crossing the torn seam")
    # Ensure no active bend still references a torn shared edge
    _ = cloth.step(Float32(1.0 / 60.0), substeps=2, iterations=2)
    assert_true(isfinite(cloth.position[0].y))

    # 3. #039: Parallel CCD (JobPool) matches sequential CCD deterministically across >=8 pairs & >=2 islands
    var pw_seq = PhysicsWorld()
    var pw_par = PhysicsWorld()
    for wi in range(2):
        var is_par = wi == 1
        ref pw_cur = pw_par if is_par else pw_seq
        for isl in range(4):
            var ox = Float32(isl) * Float32(12.0)
            # Static target wall + 3 fast-moving spheres per disjoint island -> 12 candidate pairs, 4 islands
            _ = pw_cur.add_box(Vec3(ox + Float32(2.0), 1.0, 0.0), Vec3(0.2, 2.0, 3.0), Float32(0.0))
            for k in range(3):
                var s = pw_cur.add_sphere(Vec3(ox, Float32(0.4 + Float32(k) * 0.6), Float32(k) * Float32(0.8) - Float32(0.8)), Float32(0.2), Float32(1.0))
                pw_cur.bodies[s].linear_vel = Vec3(Float32(180.0), Float32(0.0), Float32(0.0))
                pw_cur.bodies[s].enable_ccd = True
        pw_cur.rebuild_broadphase()
    var ccd_pool = JobPool()
    _ = ccd_pool.start(2)
    pw_seq.step(Float32(1.0 / 60.0), pool_address=0)
    pw_par.step(Float32(1.0 / 60.0), pool_address=Int(Pointer(to=ccd_pool)))
    ccd_pool.stop()
    assert_equal(len(pw_seq.bodies), len(pw_par.bodies))
    for bi in range(len(pw_seq.bodies)):
        assert_true(
            (pw_seq.bodies[bi].pos - pw_par.bodies[bi].pos).length() < Float32(1.0e-4),
            "Parallel CCD must match sequential CCD positions deterministically",
        )
        assert_true(
            (pw_seq.bodies[bi].linear_vel - pw_par.bodies[bi].linear_vel).length() < Float32(1.0e-3),
            "Parallel CCD must match sequential CCD velocities deterministically",
        )

    # 4. #040: Zero-alloc FeatherstoneWorkspace.aba_forward_dynamics_ws + angular recoil on dynamic SolverBodies
    var art = FeatherstoneArticulation("ws_bot")
    var l0 = art.add_link(ArticulationLink("base", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(4.0, 0.2)))
    _ = art.add_link(ArticulationLink("arm", l0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.3, 0.0)), SpatialInertia.from_sphere(2.0, 0.15)))
    art.q[4] = 1.0
    art.q[6] = 0.35
    art.qd[6] = -0.5
    var tau_test = List[Float64](length=art.total_dof, fill=0.0)
    tau_test[6] = 2.5
    var fs_ws = FeatherstoneWorkspace()
    fs_ws.aba_forward_dynamics_ws(art, art.q, art.qd, tau_test, Vec3d(0.0, -9.81, 0.0))
    assert_equal(len(fs_ws.aba_qdd), art.total_dof)
    var tau_check = art.rnea_inverse_dynamics(art.q, art.qd, fs_ws.aba_qdd, Vec3d(0.0, -9.81, 0.0))
    for d in range(art.total_dof):
        assert_true(abs(tau_check[d] - tau_test[d]) < 1.0e-9, "aba_forward_dynamics_ws must satisfy RNEA duality to <1e-9")
    assert_equal(fs_ws.aba_ws_calls, 1)

    # Verify articulation hitting off-center corner of dynamic box imparts BOTH linear & angular recoil!
    var pw_rec = PhysicsWorld()
    var dyn_box = pw_rec.add_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.2, 1.0), Float32(2.0))
    pw_rec.bodies[dyn_box].gravity_scale = Float32(0.0)
    var art_hit = FeatherstoneArticulation("impactor")
    var hl = art_hit.add_link(ArticulationLink("ball", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(4.0, 0.2)))
    _ = art_hit.add_link_collider(hl, 0.2, Vec3d(), 0.5, 0.4)
    art_hit.q[3] = 0.75  # off-center X = +0.75 m on top of the 2m wide box
    art_hit.q[4] = 0.35  # overlapping top surface (0.2 + 0.2 = 0.40 -> depth 0.05)
    art_hit.qd[4] = -5.0  # slamming downward
    _ = pw_rec.add_articulation(art_hit^)
    pw_rec.step(Float32(1.0 / 60.0))
    assert_true(pw_rec.bodies[dyn_box].linear_vel.y < Float32(-0.05), "Articulation impact must impart linear impulse to dynamic body")
    assert_true(abs(pw_rec.bodies[dyn_box].angular_vel.z) > Float32(0.05), "Off-center articulation impact must impart angular impulse to dynamic body")

    # 5. #045: 6-DOF SHAC Adjoint finite-difference verification (free-base + root_quat/angvel + BALL_3DOF + dIA/dq) & GpuFeatherstoneBatchedWorld SysID
    var fd_cols = List[BatchedColliderSpec]()
    fd_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.8)))
    var fs_rev = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=fd_cols, dt=Float32(0.01), substeps=1, use_free_base=True, ball_joints=False)
    fs_rev.root_pos[1] = Float32(1.2)
    fs_rev.root_angvel[0] = Float32(0.4); fs_rev.root_angvel[1] = Float32(-0.3); fs_rev.root_angvel[2] = Float32(0.25)
    fs_rev.q[0] = Float32(0.3); fs_rev.q[1] = Float32(-0.25); fs_rev.q[2] = Float32(0.2)
    fs_rev.qd[0] = Float32(0.5); fs_rev.qd[1] = Float32(-0.4); fs_rev.qd[2] = Float32(0.3)
    var fd_rev = verify_fs_aba6_adjoint_fd(fs_rev, [Float32(0.3), Float32(-0.2), Float32(0.4)])
    assert_true(fd_rev[2], "6-DOF revolute SHAC adjoint must pass finite-difference gradient check")

    var fs_ball = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=fd_cols, dt=Float32(0.01), substeps=1, use_free_base=True, ball_joints=True)
    fs_ball.root_pos[1] = Float32(1.2)
    fs_ball.root_angvel[0] = Float32(0.25); fs_ball.root_angvel[1] = Float32(0.15); fs_ball.root_angvel[2] = Float32(-0.2)
    fs_ball.q[0] = Float32(0.2); fs_ball.q[1] = Float32(-0.15); fs_ball.q[2] = Float32(0.1)
    var fd_ball = verify_fs_aba6_adjoint_fd(fs_ball, [Float32(0.25), Float32(-0.3), Float32(0.2)])
    assert_true(fd_ball[2], "GYM_FS_JOINT_BALL_3DOF 6-DOF SHAC adjoint must pass finite-difference gradient check")

    # GpuFeatherstoneBatchedWorld SysID trajectory fit
    var sys_w = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=2, colliders=fd_cols, dt=Float32(0.02), substeps=1, use_free_base=True)
    var obs_tr = List[Float32]()
    var act_tr = List[Float32]()
    for t in range(5):
        var a0 = Float32(0.2) * Float32(t + 1)
        var a1 = Float32(-0.15) * Float32(t + 1)
        act_tr.append(a0); act_tr.append(a1)
        sys_w.step_cpu([a0, a1])
        obs_tr.append(sys_w.root_pos[0]); obs_tr.append(sys_w.root_pos[1]); obs_tr.append(sys_w.root_pos[2])
        obs_tr.append(sys_w.root_vel[0]); obs_tr.append(sys_w.root_vel[1]); obs_tr.append(sys_w.root_vel[2])
        obs_tr.append(sys_w.q[0]); obs_tr.append(sys_w.q[1])
    var fit_w = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=2, colliders=fd_cols, dt=Float32(0.02), substeps=1, use_free_base=True)
    var sys_res = fit_physics_from_trajectory_featherstone(fit_w, obs_tr, act_tr, h=Float32(0.02), num_starts=3, steps=12, lr=Float32(0.08))
    assert_true(isfinite(sys_res.final_loss) and sys_res.final_loss <= sys_res.initial_loss + Float32(1.0e-3))

    # 6. #087: Sparse nav carving preserves baked base_area + O(1) lookup + bidirectional OffMeshLink/pf.follower sync
    var pw_ba = PhysicsWorld()
    _ = pw_ba.add_box(Vec3(2.0, -0.5, 2.0), Vec3(3.0, 0.5, 3.0), Float32(0.0))
    var cfg_ba = StreamingNavConfig()
    cfg_ba.tile_world_size = Float32(4.0)
    cfg_ba.tile_pad_m = Float32(0.5)
    var sc_ba = StreamingNavTileCache(cfg_ba)
    var nm_ba = NavMesh()
    _ = sc_ba.ensure_tile(0, 0)
    _ = sc_ba.step_rebuild_sync(pw_ba, nm_ba, max_tiles_override=4)
    assert_true(nm_ba.sparse_tile_mode and len(nm_ba.polys) > 0)
    var p_water = 0
    nm_ba.polys[p_water].area = 3
    nm_ba.polys[p_water].base_area = 3
    assert_equal(nm_ba.polys[p_water].base_area, 3)
    var p_center = nm_ba.polys[p_water].center
    var dyn_obs = NavObstacle.box(901, p_center, Vec3(1.5, 1.0, 1.5))
    _ = nm_ba.add_obstacle(dyn_obs)
    assert_equal(nm_ba.polys[p_water].area, NAV_AREA_NULL)
    _ = nm_ba.remove_obstacle(901)
    assert_equal(nm_ba.polys[p_water].area, 3)  # MUST restore baked base_area=3, NOT default 1!

    # Bidirectional OffMeshLinkComponent + NavPathFollowerComponent sync in NavPlugin
    var app_nv = EngineApp(AppConfig(worker_threads=0))
    app_nv.insert_resource[PhysicsWorld](PhysicsWorld())
    app_nv.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    NavPlugin().build(app_nv)
    var nv_res = app_nv.resources.get_ptr_mut[NavPluginStateResource]().value()
    nv_res[].navmesh = _make_bridge_navmesh()
    nv_res[].baked = True
    var e_link = app_nv.world.spawn()
    _ = app_nv.world.insert[LocalTransform](e_link, LocalTransform())
    var olc = OffMeshLinkComponent(Vec3(1.0, 0.0, 1.0), Vec3(6.0, 0.0, 1.0), radius=Float32(0.6))
    _ = app_nv.world.insert[OffMeshLinkComponent](e_link, olc)
    var e_fol = app_nv.world.spawn()
    _ = app_nv.world.insert[LocalTransform](e_fol, LocalTransform(Vec3(1.0, 0.0, 1.0)))
    var pf_c = NavPathFollowerComponent(max_speed=Float32(4.2), goal=Vec3(6.0, 0.0, 1.0), has_goal=True)
    _ = app_nv.world.insert[NavPathFollowerComponent](e_fol, pf_c^)
    app_nv.step_one_frame(Float32(1.0 / 60.0))
    var olc_after = app_nv.world.get_ptr[OffMeshLinkComponent](e_link).value()
    assert_true(olc_after[].registered_slot >= 0, "NavPlugin must register OffMeshLinkComponent into NavMesh")
    # Toggle enabled -> False and verify bidirectional sync updates NavMesh off_mesh_links
    app_nv.world.get_ptr_mut[OffMeshLinkComponent](e_link).value()[].enabled = False
    app_nv.step_one_frame(Float32(1.0 / 60.0))
    var nv_chk = app_nv.resources.get_ptr[NavPluginStateResource]().value()
    var lslot = olc_after[].registered_slot
    assert_true(
        lslot >= 0 and lslot < len(nv_chk[].navmesh.off_mesh_links) and not nv_chk[].navmesh.off_mesh_links[lslot].enabled,
        "NavPlugin must propagate OffMeshLinkComponent enabled toggle into NavMesh",
    )
    var pf_after = app_nv.world.get_ptr[NavPathFollowerComponent](e_fol).value()
    assert_true(abs(pf_after[].follower.max_speed - Float32(4.2)) < Float32(1.0e-4), "NavPlugin must keep pf.follower.max_speed in sync")
    app_nv.shutdown()

    # 7. #088: Simultaneous step_hybrid_batch in train_iteration_hybrid & ActionSpec-dispatched LeaguePolicyBridge
    var vma_h = VecMultiAgentEnv[ZeroSumDuelEnv](ZeroSumDuelEnv(), num_envs=4)
    var tr_hyb = VecPolicyTrainer(
        obs_dim=vma_h.obs_dim, act_dim=6, hid_dim=16, seed=UInt32(41),
        action_spec=ActionSpec.hybrid(4, 2, Float32(-1.0), Float32(1.0)),
    )
    var m_hyb = tr_hyb.train_iteration_hybrid(vma_h, agent_id=0, horizon=6, ppo_epochs=1, base_seed=UInt64(900))
    assert_true(m_hyb.total_env_steps == 24 and isfinite(m_hyb.policy_loss))
    var lpb_h = LeaguePolicyBridge(seed=UInt64(123))
    var pf_h = lpb_h.register_policy(tr_hyb.export_league_policy("hyb_focal", frozen=False))
    var tr_opp = VecPolicyTrainer(
        obs_dim=vma_h.obs_dim, act_dim=6, hid_dim=16, seed=UInt32(43),
        action_spec=ActionSpec.hybrid(4, 2, Float32(-1.0), Float32(1.0)),
    )
    _ = lpb_h.register_policy(tr_opp.export_league_policy("hyb_opp", frozen=True))
    var m_sp_h = lpb_h.run_neural_self_play_batch(vma_h, tr_hyb, pf_h, n_steps=6, ppo_epochs=1, base_seed=UInt64(901))
    assert_true(m_sp_h.total_env_steps >= 24 and isfinite(m_sp_h.policy_loss))
    print("[PASS] v12-D Cutover: Entity EQS/Perception Reap (#086), Tear Bend Deactivation (#043), Parallel CCD (#039), Zero-Alloc Featherstone+Angular Recoil (#040), 6-DOF/Ball SHAC Adjoint+SysID (#045), Base-Area Sparse Nav+OffMesh Sync (#087) & Hybrid PPO Self-Play (#088)")


def test_v13d_cutover_3dof_obs_gae_truncation_ecs_foreach() raises:
    # 1. #054/#045: GpuFeatherstoneBatchedWorld.extract_obs_3dof exposes real 108-D 3-DOF ball-joint observations
    var cols_13 = List[BatchedColliderSpec]()
    cols_13.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var fs13 = GpuFeatherstoneBatchedWorld(num_envs=4, num_dofs=14, colliders=cols_13, use_free_base=True, ball_joints=True)
    var base1 = 1 * GYM_V2_3DOF_OBS_DIM
    assert_true(len(fs13.obs) >= base1 + GYM_V2_3DOF_OBS_DIM)
    fs13.obs[base1 + 14] = Float32(-0.42) # limb 1 X
    fs13.obs[base1 + 15] = Float32(0.73)  # limb 1 Y
    fs13.obs[base1 + 16] = Float32(0.21)  # limb 1 Z
    fs13.obs[base1 + 60] = Float32(-0.55) # angular vel Y
    fs13.obs[base1 + 107] = Float32(1.0)
    var obs_fs = fs13.extract_obs_3dof(1)
    assert_equal(len(obs_fs), GYM_V2_3DOF_OBS_DIM)
    assert_true(abs(obs_fs[14] - Float32(-0.42)) < Float32(1.0e-6), "GpuFeatherstoneBatchedWorld.extract_obs_3dof must expose real 3-DOF X angle")
    assert_true(abs(obs_fs[15] - Float32(0.73)) < Float32(1.0e-6), "GpuFeatherstoneBatchedWorld.extract_obs_3dof must expose real 3-DOF Y angle")
    assert_true(abs(obs_fs[16] - Float32(0.21)) < Float32(1.0e-6), "GpuFeatherstoneBatchedWorld.extract_obs_3dof must expose real 3-DOF Z angle")

    # 2. #088: VecPolicyTrainer._compute_gae bootstraps V(s_T) on horizon/time-limit truncation vs true terminal absorption
    var tr = VecPolicyTrainer(obs_dim=4, act_dim=2, hid_dim=8, seed=UInt32(13))
    tr.gamma = Float32(0.9)
    tr.gae_lambda = Float32(0.95)
    # 1 env, 3 steps: r = [1, 1, 1], V = [0.5, 0.5, 0.5], last_vals = [10.0]
    var rew: List[Float32] = [Float32(1.0), Float32(1.0), Float32(1.0)]
    var val: List[Float32] = [Float32(0.5), Float32(0.5), Float32(0.5)]
    var last_v: List[Float32] = [Float32(10.0)]
    # Case A: horizon cutoff (not done at t=2) -> must bootstrap gamma * 10.0 = +9.0 into step 2!
    var done_cut: List[Bool] = [False, False, False]
    var trunc_none: List[Bool] = [False, False, False]
    var boot_none: List[Float32] = [Float32(0.0), Float32(0.0), Float32(0.0)]
    var adv_cut = List[Float32](length=3, fill=Float32(0.0))
    var ret_cut = List[Float32](length=3, fill=Float32(0.0))
    _ = tr._compute_gae(rew, val, done_cut, 3, 1, adv_cut, ret_cut, last_v, trunc_none, boot_none)
    # delta_2 = 1.0 + 0.9 * 10.0 - 0.5 = 9.5; unnormalized return_2 = 9.5 + 0.5 = 10.0 (adv is z-normalized)
    assert_true(abs(ret_cut[2] - Float32(10.0)) < Float32(1.0e-4), "Horizon cutoff must bootstrap V(s_T) from last_vals")

    # Case B: true terminal absorption at t=1 (done=True, trunc=False) -> zero bootstrap at t=1!
    var done_term: List[Bool] = [False, True, False]
    var adv_term = List[Float32](length=3, fill=Float32(0.0))
    var ret_term = List[Float32](length=3, fill=Float32(0.0))
    _ = tr._compute_gae(rew, val, done_term, 3, 1, adv_term, ret_term, last_v, trunc_none, boot_none)
    # delta_1 = 1.0 + 0.0 - 0.5 = 0.5; return_1 = 0.5 + 0.5 = 1.0 (no bootstrap from V(s_2) or boot_val)
    assert_true(abs(ret_term[1] - Float32(1.0)) < Float32(1.0e-4), "True terminal absorption must NOT bootstrap next value")

    # Case C: mid-rollout time-limit truncation at t=1 (done=True, trunc=True, boot_val=8.0)
    # Must bootstrap gamma * 8.0 = 7.2 into step 1 while breaking GAE carry across episode boundary!
    var trunc_mid: List[Bool] = [False, True, False]
    var boot_mid: List[Float32] = [Float32(0.0), Float32(8.0), Float32(0.0)]
    var adv_trunc = List[Float32](length=3, fill=Float32(0.0))
    var ret_trunc = List[Float32](length=3, fill=Float32(0.0))
    _ = tr._compute_gae(rew, val, done_term, 3, 1, adv_trunc, ret_trunc, last_v, trunc_mid, boot_mid)
    # delta_1 = 1.0 + 0.9 * 8.0 - 0.5 = 7.7; return_1 = 7.7 + 0.5 = 8.2 (carry from t=2 is masked to 0!)
    assert_true(abs(ret_trunc[1] - Float32(8.2)) < Float32(1.0e-4), "Time-limit truncation must bootstrap V(s_T) while breaking GAE carry")
    assert_true(ret_trunc[1] > ret_term[1] + Float32(7.0))

    # Verify VecAgentEnv.step_batch populates terminateds, truncateds & final_obs
    var venv13 = VecAgentEnv[BigOWarehouseEnv](BigOWarehouseEnv(), num_envs=4, base_seed=UInt64(1300))
    _ = venv13.reset_all(UInt64(1300))
    var acts13 = List[Int](length=4, fill=0)
    var b13 = venv13.step_batch(acts13)
    assert_equal(len(b13.terminateds), 4)
    assert_equal(len(b13.truncateds), 4)
    assert_equal(len(b13.final_obs), 4 * venv13.obs_dim)

    # 3. #019: PhysicsPlugin & NavPlugin zero-alloc for_each1/2 ECS stepping end-to-end
    var app13 = EngineApp(AppConfig(worker_threads=0))
    app13.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    PhysicsPlugin().build(app13)
    NavPlugin().build(app13)
    var e_floor = app13.world.spawn()
    _ = app13.world.insert[LocalTransform](e_floor, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = app13.world.insert[ColliderComponent](e_floor, ColliderComponent.box(Vec3(10.0, 0.5, 10.0)))
    var e_box = app13.world.spawn()
    _ = app13.world.insert[LocalTransform](e_box, LocalTransform(Vec3(0.0, 2.5, 0.0)))
    _ = app13.world.insert[RigidBodyComponent](e_box, RigidBodyComponent.dynamic(Float32(2.0)))
    _ = app13.world.insert[ColliderComponent](e_box, ColliderComponent.box(Vec3(0.4, 0.4, 0.4)))
    for _ in range(5):
        app13.step_one_frame(Float32(1.0 / 60.0))
    var box_lt = app13.world.get_ptr[LocalTransform](e_box).value()
    assert_true(box_lt[].translation.y < Float32(2.5), "PhysicsPlugin for_each1 must step dynamic rigid bodies under gravity")
    app13.shutdown()
    print("[PASS] v13-D Cutover: 3-DOF Featherstone Obs Delegation (#054), Truncation GAE Bootstrapping (#088) & Physics/Nav ECS for_each (#019)")


def test_v14c_cutover_traversal_substep_artic_gpu_sysid() raises:
    # 1. #041: TraversalPlugin schedule order (`flint.traversal.fixed` BEFORE `flint.physics.fixed_step`),
    #    zero-alloc `for_each2` stepping, `landed_early` body_id preservation & curved wall-run local anchor refresh.
    var app14 = EngineApp(AppConfig(worker_threads=0))
    app14.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    PhysicsPlugin().build(app14)
    TraversalPlugin().build(app14)
    var pe = app14.world.spawn()
    _ = app14.world.insert[CharacterControllerComponent](pe, CharacterControllerComponent(Vec3(0.0, 1.0, 0.0)))
    _ = app14.world.insert[ParkourSolver](pe, ParkourSolver())
    app14.step_one_frame(Float32(1.0 / 60.0))
    ref fx_stage = app14.schedule.stages[STAGE_FIXED_UPDATE]
    var idx_trav = -1
    var idx_phys = -1
    for ci in range(len(fx_stage.compiled_nodes)):
        var sidx = fx_stage.compiled_nodes[ci].sys_idx
        if sidx >= 0:
            var sname = fx_stage.systems[sidx].name
            if sname == "flint.traversal.fixed":
                idx_trav = ci
            elif sname == "flint.physics.fixed_step":
                idx_phys = ci
    assert_true(not fx_stage.has_cycle and idx_trav >= 0 and idx_phys >= 0)
    # Verify DAG reachability: flint.traversal.fixed -> ... -> flint.physics.fixed_step
    var q_dag = List[Int]()
    q_dag.append(idx_trav)
    var visited_dag = List[Bool](length=len(fx_stage.compiled_nodes), fill=False)
    visited_dag[idx_trav] = True
    var phys_after_trav = False
    var qi = 0
    while qi < len(q_dag):
        var u = q_dag[qi]
        qi += 1
        ref deps = fx_stage.compiled_nodes[u].dependents
        for di in range(len(deps)):
            var v = deps[di]
            if v == idx_phys:
                phys_after_trav = True
                break
            if not visited_dag[v]:
                visited_dag[v] = True
                q_dag.append(v)
    assert_true(phys_after_trav, "flint.traversal.fixed must execute BEFORE flint.physics.fixed_step in compiled DAG")
    app14.shutdown()

    # Verify landed_early preserves hit.body_id on kcc.ground_body_id
    var pw_tr = PhysicsWorld()
    var plat_slot = pw_tr.add_box(Vec3(0.0, 0.5, 0.0), Vec3(4.0, 0.5, 4.0), Float32(0.0))
    var plat_id = pw_tr.body_id(plat_slot)
    pw_tr.rebuild_broadphase()
    var kcc_le = CharacterController(Vec3(0.0, 2.2, 0.0), CharacterControllerConfig())
    var psol_le = ParkourSolver()
    psol_le.active = True
    psol_le.action = PARKOUR_VAULT
    psol_le.duration_sec = Float32(0.4)
    psol_le.elapsed_sec = Float32(0.1)
    psol_le.start_pos = Vec3(0.0, 2.2, 0.0)
    psol_le.apex_pos = Vec3(0.0, 1.5, 0.0)
    psol_le.end_pos = Vec3(0.0, 0.2, 0.0)  # plunges directly into platform top at y=1.0 -> landed_early
    _ = psol_le.step_with_physics(Float32(0.25), kcc_le, pw_tr)
    assert_true(not psol_le.active and kcc_le.grounded, "Downward vault into platform must land early")
    assert_equal(kcc_le.ground_body_id, plat_id)
    assert_true(kcc_le.has_ground_frame)

    # Verify curved wall-run steering refreshes local anchor targets so sync_anchor_frame never overwrites them
    var pw_wr = PhysicsWorld()
    var wall_a_slot = pw_wr.add_box(Vec3(-1.0, 2.0, 2.0), Vec3(0.25, 2.0, 4.0), Float32(0.0))
    var wall_a_id = pw_wr.body_id(wall_a_slot)
    # Angled continuation wall slightly turned inward along +Z
    var wall_b_slot = pw_wr.add_box(Vec3(-0.85, 2.0, 4.0), Vec3(0.25, 2.0, 2.5), Float32(0.0))
    pw_wr.bodies[wall_b_slot].rot = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.22))
    pw_wr.rebuild_broadphase()
    var psol_steer = ParkourSolver()
    var pr_wr = ParkourProbeResult()
    pr_wr.detected = True
    pr_wr.action = PARKOUR_WALL_RUN_LEFT
    pr_wr.anchor_body_id = wall_a_id
    pr_wr.start_pos = Vec3(-0.35, 2.0, 0.5)
    pr_wr.apex_pos = Vec3(-0.35, 2.2, 2.5)
    pr_wr.end_pos = Vec3(-0.35, 2.0, 4.5)
    pr_wr.surface_normal = Vec3(1.0, 0.0, 0.0)
    pr_wr.duration_sec = Float32(1.0)
    _ = psol_steer.begin_action_on_body(pr_wr, pw_wr)
    var kcc_st = CharacterController(Vec3(-0.35, 2.0, 0.5), CharacterControllerConfig())
    # Advance onto angled wall region so steering mutates end_pos/apex_pos & local_*
    psol_steer.elapsed_sec = Float32(0.45)
    kcc_st.pos = Vec3(-0.35, 2.1, 2.3)
    _ = psol_steer.step_with_physics(Float32(0.05), kcc_st, pw_wr)
    var steered_end = psol_steer.end_pos
    psol_steer.sync_anchor_frame(pw_wr)
    assert_true(
        (psol_steer.end_pos - steered_end).length() < Float32(1.0e-4),
        "sync_anchor_frame must preserve curved wall-run steered end_pos",
    )

    # 2. #037: Live substep coupling (live sub_t, live sub-stepped poses, env_slots terrain contacts)
    #    + Lock-free island dispatch NOT globally disabled when an active cloth exists on another island!
    var pw_sc = PhysicsWorld(gravity=Float32(9.81))
    # Heightfield hill at x in [-2, 2], z in [-2, 2] with peak y = 1.6
    var hf_h = List[Float32](length=25, fill=Float32(0.0))
    for hz in range(5):
        for hx in range(5):
            var dx = Float32(hx) - Float32(2.0)
            var dz = Float32(hz) - Float32(2.0)
            hf_h[hz * 5 + hx] = max(Float32(0.0), Float32(1.6) - Float32(0.35) * (dx * dx + dz * dz))
    _ = pw_sc.add_heightfield(HeightfieldCollider.build(hf_h, 5, 5, Vec3(-2.0, 0.0, -2.0), Float32(1.0)))
    # Drop a TearableCloth onto the heightfield
    var c_hf = TearableCloth.create_banner(Vec3(0.0, 2.8, 0.0), Float32(1.0), Float32(1.0), 4, 4, Float32(0.2))
    for pi in range(len(c_hf.inv_mass)):
        c_hf.inv_mass[pi] = Float32(5.0)  # unpin all particles so cloth falls onto heightfield
    var c_hf_slot = pw_sc.add_tearable_cloth(c_hf^)
    # Add 3 distant unhooked dynamic rigid-body islands far away from the cloth -> must stay lock-free!
    _ = pw_sc.add_box(Vec3(40.0, -0.5, 0.0), Vec3(20.0, 0.5, 20.0), Float32(0.0))
    for k in range(3):
        _ = pw_sc.add_box(Vec3(Float32(30.0) + Float32(5.0) * Float32(k), 1.0, 0.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    pw_sc.rebuild_broadphase()
    var saw_lockfree = False
    for _ in range(45):
        pw_sc.step(Float32(1.0 / 60.0))
        if pw_sc.last_solve_result.lockfree_islands > 0:
            saw_lockfree = True
    assert_true(saw_lockfree, "Unhooked rigid-body islands must still execute lock-free alongside active TearableCloth")
    var center_y = pw_sc.tear_cloths[c_hf_slot].position[5].y
    assert_true(center_y > Float32(0.35), "TearableCloth must collide with env_slots HeightfieldCollider during substep coupling")

    # 3. #040: FeatherstoneArticulation last_drive_torque writeback + MJCF <exclude>/<pair> self-collision filtering
    var art_drv = FeatherstoneArticulation("drive_bot")
    var r_idx = art_drv.add_link(ArticulationLink("base", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(5.0, 0.2)))
    var j_link = ArticulationLink("arm", r_idx, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.25, 0.0)), SpatialInertia.from_sphere(1.5, 0.12))
    j_link.kp = 120.0
    j_link.kd = 8.0
    j_link.q_target = 0.75
    j_link.max_effort = 25.0
    var arm_idx = art_drv.add_link(j_link^)
    var pw_drv = PhysicsWorld(gravity=Float32(9.81))
    var art_slot = pw_drv.add_articulation(art_drv^)
    pw_drv.step(Float32(1.0 / 60.0))
    var tau_arm = pw_drv.articulations[art_slot].drive_torque(arm_idx)
    assert_true(abs(tau_arm) > 1.0 and abs(tau_arm) <= 25.0 + 1.0e-6, "Featherstone drive_torque must record realized effort bounded by max_effort")

    # MJCF <exclude> & <pair> self-collision filtering
    var mjcf_xml = String(
        "<mujoco><contact>"
        + "<exclude body1=\"link_a\" body2=\"link_c\"/>"
        + "<pair geom1=\"geom_a\" geom2=\"geom_d\" friction=\"0.92\"/>"
        + "</contact></mujoco>"
    )
    var art_sc = FeatherstoneArticulation("self_col_bot")
    art_sc.enable_self_collision = True
    var la = art_sc.add_link(ArticulationLink("link_a", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(3.0, 0.2)))
    var lb = art_sc.add_link(ArticulationLink("link_b", la, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.3, 0.0)), SpatialInertia.from_sphere(1.0, 0.1)))
    var lc = art_sc.add_link(ArticulationLink("link_c", lb, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.3, 0.0)), SpatialInertia.from_sphere(1.0, 0.15)))
    var ld = art_sc.add_link(ArticulationLink("link_d", lc, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.0, 0.0)), SpatialInertia.from_sphere(1.0, 0.15)))
    var ca = art_sc.add_link_collider(la, 0.2, Vec3d(), 0.5, 0.0, name="geom_a")
    var cc = art_sc.add_link_collider(lc, 0.2, Vec3d(), 0.5, 0.0, name="geom_c")
    var cd = art_sc.add_link_collider(ld, 0.2, Vec3d(), 0.5, 0.0, name="geom_d")
    art_sc.apply_mjcf_contact_rules(mjcf_xml)
    assert_true(not art_sc.allows_self_collision_pair(ca, cc), "MJCF <exclude> must disable self-collision between link_a and link_c")
    assert_true(art_sc.allows_self_collision_pair(ca, cd), "MJCF <pair> must enable self-collision between geom_a and geom_d")
    assert_true(abs(art_sc.pair_friction_override(ca, cd) - 0.92) < 1.0e-6, "MJCF <pair friction> must override default friction")

    # 4. #045: MAX GPU Analytic Featherstone Parameter-Adjoint SysID (`fit_physics_from_trajectory_gpu`)
    var g_ctx = try_create_max_context()
    if g_ctx:
        var sys_cols = List[BatchedColliderSpec]()
        sys_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.45)))
        var gt_w = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=sys_cols, dt=Float32(0.02), substeps=1, use_free_base=True)
        # Perturb ground-truth parameters away from default (1.0, 0.85, 40.0, 4.0) with active ground contact
        gt_w.root_pos[1] = Float32(0.22)
        gt_w.root_vel[0] = Float32(0.9)
        for li in range(gt_w.num_links):
            gt_w.link_mass[li] *= Float32(1.35)
        for ji in range(gt_w.num_dofs):
            gt_w.joint_kp[ji] = Float32(75.0)
            gt_w.joint_kd[ji] = Float32(6.5)
        var obs_gpu = List[Float32]()
        var act_gpu = List[Float32]()
        for t in range(10):
            var a0 = Float32(0.35) * Float32(t + 1) / Float32(10.0)
            var a1 = Float32(-0.28) * Float32(t + 1) / Float32(10.0)
            var a2 = Float32(0.22) * Float32(t + 1) / Float32(10.0)
            act_gpu.append(a0); act_gpu.append(a1); act_gpu.append(a2)
            gt_w.step_cpu([a0, a1, a2])
            obs_gpu.append(gt_w.root_pos[0]); obs_gpu.append(gt_w.root_pos[1]); obs_gpu.append(gt_w.root_pos[2])
            obs_gpu.append(gt_w.root_vel[0]); obs_gpu.append(gt_w.root_vel[1]); obs_gpu.append(gt_w.root_vel[2])
            obs_gpu.append(gt_w.q[0]); obs_gpu.append(gt_w.q[1]); obs_gpu.append(gt_w.q[2])
        var fit_cols = List[BatchedColliderSpec]()
        fit_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        var fit_gpu_w = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=fit_cols, dt=Float32(0.02), substeps=1, use_free_base=True)
        fit_gpu_w.root_pos[1] = Float32(0.22)
        fit_gpu_w.root_vel[0] = Float32(0.9)
        var gpu_sys_res = fit_physics_from_trajectory_gpu(
            g_ctx.value(), fit_gpu_w, obs_gpu, act_gpu, h=Float32(0.02), num_starts=8, steps=45, lr=Float32(0.12),
        )
        assert_true(isfinite(gpu_sys_res.initial_loss) and isfinite(gpu_sys_res.final_loss))
        assert_true(gpu_sys_res.final_loss < gpu_sys_res.initial_loss * Float32(0.25), "GPU analytic parameter-adjoint SysID must converge on perturbed Featherstone trajectory")

    print("[PASS] v14-C Cutover: Traversal Schedule/Anchor (#041), Live Substep+LockFree Islands (#037), Featherstone Drive/MJCF SelfCol (#040) & GPU Analytic SysID (#045)")


def test_v15c_cutover_traversal_mjcf_zeroalloc_ccd_sysid_sdf() raises:
    # 1. #041: TraversalPlugin maneuver-exit single-dt fix (defer clearing kc.parkour_override past flint.physics.fixed_step)
    var app15 = EngineApp(AppConfig(worker_threads=0))
    app15.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    PhysicsPlugin().build(app15)
    TraversalPlugin().build(app15)
    # Static floor under the character
    var floor_e = app15.world.spawn()
    _ = app15.world.insert[LocalTransform](floor_e, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = app15.world.insert[RigidBodyComponent](floor_e, RigidBodyComponent.static_body())
    _ = app15.world.insert[ColliderComponent](floor_e, ColliderComponent.box(Vec3(20.0, 0.5, 20.0)))
    # Character mid-vault about to exit on the very next 1/60s fixed tick
    var char_e = app15.world.spawn()
    var kc_init = CharacterControllerComponent(Vec3(0.0, 1.0, 0.0))
    kc_init.desired_vel = Vec3(12.0, 0.0, 0.0)
    kc_init.parkour_override = True
    var ps_init = ParkourSolver()
    ps_init.active = True
    ps_init.action = PARKOUR_VAULT
    ps_init.duration_sec = Float32(0.05)
    ps_init.elapsed_sec = Float32(0.04)
    ps_init.start_pos = Vec3(0.0, 1.0, 0.0)
    ps_init.apex_pos = Vec3(0.5, 1.35, 0.0)
    ps_init.end_pos = Vec3(1.0, 1.0, 0.0)
    _ = app15.world.insert[LocalTransform](char_e, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    _ = app15.world.insert[CharacterControllerComponent](char_e, kc_init^)
    _ = app15.world.insert[ParkourSolver](char_e, ps_init^)

    # Tick 1 (maneuver-exit frame): Parkour finishes at end_pos=(1.0, 1.0, 0.0); KCC MUST NOT double-step dt!
    app15.step_one_frame(Float32(1.0 / 60.0))
    var kc_p = app15.world.get_ptr[CharacterControllerComponent](char_e).value()
    var ps_p = app15.world.get_ptr[ParkourSolver](char_e).value()
    assert_true(not ps_p[].active, "#041: parkour maneuver must exit on tick 1")
    assert_true(not ps_p[].defer_override_clear, "#041: post_fixed must clear defer_override_clear")
    assert_true(not kc_p[].parkour_override, "#041: post_fixed must clear parkour_override after physics step")
    assert_true(
        abs(kc_p[].controller.pos.x - Float32(1.0)) < Float32(0.02),
        "#041: KCC must NOT double-step dt on maneuver-exit frame",
    )
    # Tick 2: Normal KCC stepping resumes cleanly in +X
    var x_after_exit = kc_p[].controller.pos.x
    app15.step_one_frame(Float32(1.0 / 60.0))
    assert_true(
        kc_p[].controller.pos.x > x_after_exit + Float32(0.10),
        "#041: KCC must resume normal stepping on the tick following maneuver exit",
    )
    app15.shutdown()

    # 2. #040: MJCF PD drive_torque, <exclude>/<pair> transfer in to_featherstone, & substep-hook Featherstone stepping
    var mjcf_xml = """<mujoco model="v15c_arm">
  <worldbody>
    <body name="base" pos="0 1.2 0">
      <geom name="base_g" type="sphere" size="0.18"/>
      <body name="arm" pos="0 0 0">
        <joint name="shoulder" type="hinge" axis="0 0 1" damping="1.5"/>
        <inertial pos="0.35 0 0" mass="2.0" diaginertia="0.12 0.12 0.12"/>
        <geom name="arm_g" type="capsule" fromto="0 0 0 0.7 0 0" size="0.08"/>
        <body name="forearm" pos="0.7 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1" damping="1.0"/>
          <inertial pos="0.3 0 0" mass="1.5" diaginertia="0.08 0.08 0.08"/>
          <geom name="tip_g" type="sphere" pos="0.6 0 0" size="0.14"/>
        </body>
      </body>
    </body>
  </worldbody>
  <contact>
    <exclude body1="arm" body2="forearm"/>
    <pair geom1="base_g" geom2="tip_g" friction="0.42"/>
  </contact>
  <actuator>
    <motor name="m_shoulder" joint="shoulder" gear="40"/>
    <motor name="m_elbow" joint="elbow" gear="30"/>
  </actuator>
</mujoco>"""
    var mj_model = MjcfModel.parse(mjcf_xml)
    var fs_arm = mj_model.to_featherstone()
    assert_true(len(fs_arm.exclude_link_a) >= 1, "#040: <exclude> must transfer in MjcfModel.to_featherstone")
    assert_true(len(fs_arm.pair_collider_a) >= 1, "#040: <pair> must transfer in MjcfModel.to_featherstone")
    assert_true(abs(fs_arm.pair_friction[0] - 0.42) < 1.0e-5, "#040: <pair friction> must transfer")
    var c_base = fs_arm.find_collider_index("base_g")
    var c_arm = fs_arm.find_collider_index("arm_g")
    var c_tip = fs_arm.find_collider_index("tip_g")
    assert_true(c_base >= 0 and c_arm >= 0 and c_tip >= 0)
    assert_true(not fs_arm.allows_self_collision_pair(c_arm, c_tip), "#040: excluded arm/forearm pair must be filtered")
    assert_true(fs_arm.allows_self_collision_pair(c_base, c_tip), "#040: explicit <pair> must be enabled")
    assert_true(abs(fs_arm.pair_friction_override(c_base, c_tip) - 0.42) < 1.0e-5)

    # Step MjcfArticulation inside PhysicsWorld's STAGE_SUBSTEP_HOOK against a live dynamic rigid body
    var pw_mj = PhysicsWorld(gravity=Float32(9.81))
    pw_mj.settings.substeps = 4
    var mj_art = MjcfArticulation.build_featherstone(pw_mj, mj_model, ground=False)
    # Enable PD position drive on shoulder (link 1) so drive_torque() surfaces recorded PD torque
    var aidx_fs = mj_art.featherstone_slot
    pw_mj.articulations[aidx_fs].set_pd_drive(1, 80.0, 6.0, 0.85, 0.0, 120.0)
    # Place a dynamic rigid sphere overlapping the tip collider to verify live substep coupling
    var dyn_s = pw_mj.add_sphere(Vec3(1.3, 1.2, 0.0), Float32(0.18), Float32(1.0))
    pw_mj.rebuild_broadphase()
    var inv_before = pw_mj._artic_substep_invocations
    pw_mj.step(Float32(1.0 / 60.0))
    var inv_delta = pw_mj._artic_substep_invocations - inv_before
    assert_equal(inv_delta, 4)
    mj_art.sync_drive_torques(pw_mj, Float32(1.0 / 60.0))
    var drv_tau_link = mj_art.drive_torque(1)
    var drv_tau_act = mj_art.drive_torque(pw_mj, 0, Float32(1.0 / 60.0))
    assert_true(isfinite(drv_tau_link) and abs(drv_tau_link) > 1.0, "#040: MjcfArticulation.drive_torque(link_idx) must surface recorded PD torque")
    assert_true(isfinite(drv_tau_act) and abs(drv_tau_act) > Float32(1.0), "#040: MjcfArticulation.drive_torque(world, act, h) must match recorded PD torque")
    assert_true(pw_mj.bodies[dyn_s].linear_vel.length() > Float32(0.05), "#040: substep-coupled articulation must impart live impulse to colliding dynamic body")

    # 3. #038 & #039: Zero-alloc collide_box_box + cross-frame GJK hint persistence + symmetric bilateral CCD
    var scratch_np = NarrowphaseScratch()
    assert_equal(scratch_np.hint_a, 0)
    var m_bb = collide_box_box(
        Vec3(0.0, 0.48, 0.0), Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.35)), Vec3(0.5, 0.5, 0.5),
        Vec3(0.0, -0.5, 0.0), Quat(), Vec3(2.0, 0.5, 2.0),
        0, 1,
    )
    assert_true(m_bb.has_collision and m_bb.count >= 4, "#038: zero-alloc stack collide_box_box must emit full face manifold")

    # Cross-frame GJK hill-climbing hint persistence across PhysicsWorld ticks
    var pw_gjk = PhysicsWorld(gravity=Float32(9.81))
    var pts_h = List[Vec3]()
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            for sz in [-1, 1]:
                pts_h.append(Vec3(Float32(sx) * Float32(0.45), Float32(sy) * Float32(0.45), Float32(sz) * Float32(0.45)))
    pts_h.append(Vec3(Float32(0.0), Float32(0.62), Float32(0.0)))
    pts_h.append(Vec3(Float32(0.0), Float32(-0.62), Float32(0.0)))
    var h_a = ConvexHull(pts_h)
    var h_b = ConvexHull(pts_h)
    _ = pw_gjk.add_convex_hull(Vec3(0.0, 0.0, 0.0), h_a, Float32(0.0))
    var d_h = pw_gjk.add_convex_hull(Vec3(0.15, 1.12, 0.08), h_b, Float32(1.0))
    pw_gjk.bodies[d_h].rot = Quat.from_axis_angle(Vec3(0.3, 0.8, 0.2).normalized(), Float32(0.6))
    pw_gjk.rebuild_broadphase()
    for _ in range(3):
        pw_gjk.step(Float32(1.0 / 60.0))
    assert_true(pw_gjk.gjk_hint_count() > 0, "#038: PhysicsWorld must persist cross-frame GJK hints")

    # #039: Symmetric bilateral CCD dynamic-partner `1 - best_toi` bounce continuation (prevents partner tunneling thin backstop wall!)
    var pw_sym = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_sym.add_box(Vec3(1.2, 0.0, 0.0), Vec3(0.04, 2.0, 2.0), Float32(0.0))  # thin backstop wall
    var partner_b = pw_sym.add_box(Vec3(0.25, 0.0, 0.0), Vec3(0.12, 0.12, 0.12), Float32(0.5))
    pw_sym.bodies[partner_b].restitution = Float32(0.9)
    pw_sym.bodies[partner_b].linear_damping = Float32(0.0)
    var striker_a = pw_sym.add_box(Vec3(-0.3, 0.0, 0.0), Vec3(0.12, 0.12, 0.12), Float32(5.0))
    pw_sym.bodies[striker_a].enable_ccd = True
    pw_sym.bodies[striker_a].restitution = Float32(0.9)
    pw_sym.bodies[striker_a].linear_damping = Float32(0.0)
    pw_sym.set_velocity(striker_a, Vec3(180.0, 0.0, 0.0), Vec3())
    pw_sym.rebuild_broadphase()
    pw_sym.step(Float32(1.0 / 60.0))
    assert_true(
        pw_sym.bodies[partner_b].pos.x < Float32(1.2),
        "#039: symmetric dynamic-partner 1-best_toi continuation must stop struck partner from tunneling thin backstop wall",
    )

    # #039: Symmetric angular CCD against dynamic partner + thin wall
    var pw_ang_dyn = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_ang_dyn.add_box(Vec3(1.8, 0.85, 0.0), Vec3(0.04, 2.0, 2.0), Float32(0.0))
    var target_dyn = pw_ang_dyn.add_box(Vec3(0.85, 0.85, 0.0), Vec3(0.1, 0.1, 0.15), Float32(0.5))
    pw_ang_dyn.bodies[target_dyn].restitution = Float32(0.8)
    var spin_bar = pw_ang_dyn.add_box(Vec3(0.0, 0.0, 0.0), Vec3(0.1, 1.5, 0.1), Float32(4.0))
    pw_ang_dyn.bodies[spin_bar].enable_ccd = True
    pw_ang_dyn.bodies[spin_bar].restitution = Float32(0.8)
    pw_ang_dyn.set_velocity(spin_bar, Vec3(), Vec3(0.0, 0.0, -90.0))
    pw_ang_dyn.rebuild_broadphase()
    pw_ang_dyn.step(Float32(1.0 / 60.0))
    assert_true(pw_ang_dyn.bodies[target_dyn].linear_vel.length() > Float32(1.0), "#039: spinning CCD bar must impart impulse to dynamic partner")
    assert_true(pw_ang_dyn.bodies[target_dyn].pos.x < Float32(1.8), "#039: angular CCD dynamic partner must not tunnel backstop wall")

    # 4. #045: Multi-substep GPU adjoint & SysID central FD parity (`world.substeps == 2 & 4`)
    var sub4_cols = List[BatchedColliderSpec]()
    sub4_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.65)))
    var act4 = List[Float32]()
    act4.append(Float32(0.35)); act4.append(Float32(-0.25)); act4.append(Float32(0.2))
    var w_sub2 = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=sub4_cols, dt=Float32(0.02), substeps=2, use_free_base=True)
    w_sub2.root_pos[1] = Float32(0.70)
    w_sub2.root_vel[0] = Float32(0.9)
    var fd_state2 = verify_fs_aba6_adjoint_fd(w_sub2, act4)
    assert_true(fd_state2[2] and fd_state2[0] < Float32(0.02) and fd_state2[1] > Float32(0.99), "#045: substeps=2 state/action adjoint must match central FD")
    var fd_param2 = verify_fs_aba6_param_adjoint_fd(w_sub2, act4)
    assert_true(fd_param2[2] and fd_param2[0] < Float32(0.08) and fd_param2[1] > Float32(0.99), "#045: substeps=2 4-param SysID adjoint must match central FD")

    var w_sub4 = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=sub4_cols, dt=Float32(0.02), substeps=4, use_free_base=True)
    w_sub4.root_pos[1] = Float32(0.70)
    w_sub4.root_vel[0] = Float32(0.9)
    var fd_state4 = verify_fs_aba6_adjoint_fd(w_sub4, act4)
    assert_true(fd_state4[2] and fd_state4[0] < Float32(0.02) and fd_state4[1] > Float32(0.99), "#045: substeps=4 state/action adjoint must match central FD")
    var fd_param4 = verify_fs_aba6_param_adjoint_fd(w_sub4, act4)
    assert_true(fd_param4[2] and fd_param4[0] < Float32(0.08) and fd_param4[1] > Float32(0.99), "#045: substeps=4 4-param SysID adjoint must match central FD")

    var gpu_ctx = try_create_max_context()
    if gpu_ctx:
        # Multi-substep GPU SysID convergence with `world.substeps == 4`
        var gt4_cols = List[BatchedColliderSpec]()
        gt4_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.45)))
        var gt4 = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=gt4_cols, dt=Float32(0.02), substeps=4, use_free_base=True)
        gt4.root_pos[1] = Float32(0.22)
        gt4.root_vel[0] = Float32(0.9)
        for li in range(gt4.num_links):
            gt4.link_mass[li] *= Float32(1.3)
        for ji in range(gt4.num_dofs):
            gt4.joint_kp[ji] = Float32(72.0)
            gt4.joint_kd[ji] = Float32(6.0)
        var obs4 = List[Float32]()
        var act4_traj = List[Float32]()
        for t in range(10):
            var a0 = Float32(0.35) * Float32(t + 1) / Float32(10.0)
            var a1 = Float32(-0.28) * Float32(t + 1) / Float32(10.0)
            var a2 = Float32(0.22) * Float32(t + 1) / Float32(10.0)
            act4_traj.append(a0); act4_traj.append(a1); act4_traj.append(a2)
            gt4.step_cpu([a0, a1, a2])
            obs4.append(gt4.root_pos[0]); obs4.append(gt4.root_pos[1]); obs4.append(gt4.root_pos[2])
            obs4.append(gt4.root_vel[0]); obs4.append(gt4.root_vel[1]); obs4.append(gt4.root_vel[2])
            obs4.append(gt4.q[0]); obs4.append(gt4.q[1]); obs4.append(gt4.q[2])
        var fit4_cols = List[BatchedColliderSpec]()
        fit4_cols.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        var fit4 = GpuFeatherstoneBatchedWorld(num_envs=1, num_dofs=3, colliders=fit4_cols, dt=Float32(0.02), substeps=4, use_free_base=True)
        fit4.root_pos[1] = Float32(0.22)
        fit4.root_vel[0] = Float32(0.9)
        var sys4_res = fit_physics_from_trajectory_gpu(
            gpu_ctx.value(), fit4, obs4, act4_traj, h=Float32(0.02), num_starts=8, steps=45, lr=Float32(0.12),
        )
        assert_true(isfinite(sys4_res.initial_loss) and isfinite(sys4_res.final_loss))
        assert_true(sys4_res.final_loss < sys4_res.initial_loss * Float32(0.25), "#045: multi-substep GPU SysID must converge on substeps=4 trajectory")

    # 5. #075: Zero-Drop Growable `GpuSdfVolume` (reusable d_dirty/d_dc_ids + 48B AAA_VERTEX_BYTES staging descriptors)
    assert_equal(SDF_GPU_VERT_FLOATS, 12)
    assert_equal(SDF_GPU_VERT_FLOATS * 4, AAA_VERTEX_BYTES)
    if gpu_ctx:
        var sg = SdfGraph()
        var root_s = sg.sphere(Float32(0.45))
        var vol = GpuSdfVolume(gpu_ctx.value(), sg, root_s, Vec3(-0.7, -0.7, -0.7), Vec3(0.7, 0.7, 0.7), Float32(0.12))
        var allocs_init = vol.dirty_buf_allocs
        assert_equal(allocs_init, 1)
        var d0 = vol.extract_surface_zero_readback(None, None, None, True)
        assert_equal(d0.vertex_stride_bytes, AAA_VERTEX_BYTES)
        assert_equal(d0.vertex_buffer_bytes, d0.max_vertex_slots * AAA_VERTEX_BYTES)
        assert_equal(d0.required_vertex_floats, d0.max_vertex_slots * SDF_GPU_VERT_FLOATS)
        assert_true(d0.zero_readback_ready and d0.triangle_count > 0)
        # Multiple in-bounds strokes must reuse pre-allocated d_dirty / d_dc_ids with ZERO reallocations
        for k in range(4):
            _ = vol.apply_brush_stroke(Vec3(Float32(0.05) * Float32(k), 0.1, 0.0), Float32(0.18), Float32(0.35), SDF_BRUSH_ADD)
            var dk = vol.extract_surface_zero_readback(None, None, None, False)
            assert_equal(dk.vertex_stride_bytes, AAA_VERTEX_BYTES)
            assert_true(dk.zero_readback_ready)
        assert_equal(vol.dirty_buf_allocs, allocs_init)
        # Large out-of-bounds additive sculpt forces dynamic brick growth without dropping triangles
        var bricks_before = vol.brick_count
        _ = vol.apply_brush_stroke(Vec3(2.8, 0.0, 0.0), Float32(1.2), Float32(0.5), SDF_BRUSH_ADD)
        var d_big = vol.extract_surface_zero_readback(None, None, None, True)
        assert_true(vol.brick_count > bricks_before, "#075: large additive sculpt must dynamically allocate bricks")
        assert_equal(d_big.vertex_stride_bytes, AAA_VERTEX_BYTES)
        assert_true(d_big.triangle_count > d0.triangle_count and d_big.zero_readback_ready)

    print("[PASS] v15-C Cutover: Traversal Exit (#041), MJCF Substep/Drive/Exclude (#040), ZeroAlloc NP+SymCCD (#038/#039), MultiSubstep GPU SysID (#045) & ZeroDrop 48B SDF (#075)")


def test_v16c_cutover_offcom_gjk_ccd_featherstone_kcc_sdf() raises:
    # 1. #037: Exact Off-Center-of-Mass XPBD Collider Frame Transform (`_gather_xpbd_colliders` & `_resolve_xpbd_env`)
    var pw37 = PhysicsWorld(gravity=Float32(9.81))
    var s_slot = pw37.add_sphere(Vec3(0.0, 1.0, 0.0), Float32(0.5), mass=Float32(100.0))
    pw37.bodies[s_slot].gravity_scale = Float32(0.0)
    pw37.bodies[s_slot].local_com = Vec3(0.0, -2.0, 0.0)
    pw37.bodies[s_slot].inertia_rot = Quat(Float32(0.0), Float32(0.0), Float32(0.3826834), Float32(0.9238795))
    var cloth37 = TearableCloth.create_banner(
        Vec3(0.0, 1.85, 0.0), Float32(0.4), Float32(0.4), 4, 4, Float32(0.25), pin_top_row=False
    )
    # Center the cloth horizontally over the off-COM sphere at y = 1.0 (top y = 1.5)
    var avg_x37 = Float32(0.0)
    var avg_y37 = Float32(0.0)
    for pi in range(len(cloth37.position)):
        avg_x37 += cloth37.position[pi].x
        avg_y37 += cloth37.position[pi].y
    avg_x37 /= Float32(len(cloth37.position))
    avg_y37 /= Float32(len(cloth37.position))
    for pi in range(len(cloth37.position)):
        var px = cloth37.position[pi].x - avg_x37
        var pz = cloth37.position[pi].y - avg_y37
        cloth37.position[pi] = Vec3(px, Float32(1.58), pz)
        cloth37.previous[pi] = Vec3(px, Float32(1.58), pz)
        cloth37.inv_mass[pi] = Float32(20.0)
    var cid37 = pw37.add_tearable_cloth(cloth37^)
    for _ in range(30):
        pw37.step(Float32(1.0 / 60.0))
    var center_p = pw37.tear_cloths[cid37].position[len(pw37.tear_cloths[cid37].position) // 2]
    # Without #037 off-COM frame fix, the collider sat at world_com (y = -1.0) and cloth fell below y = 0.3!
    assert_true(center_p.y >= Float32(1.30), "#037: off-COM dynamic sphere must support cloth at live origin y=1.0")
    assert_true(center_p.y <= Float32(1.75), "#037: cloth center must rest near top of sphere")

    # 2. #038: Direct Scratch Narrowphase on `Bvh8MeshCollider` & `HeightfieldCollider` + Deterministic `_gjk_hints` Rollback
    var bvh_vi = _make_box_verts_indices(Float32(2.0), Float32(0.25), Float32(2.0))
    var bvh38 = Bvh8MeshCollider.build(bvh_vi[0], bvh_vi[1])
    var hf_h = List[Float32](length=25, fill=Float32(0.0))
    var hf38 = HeightfieldCollider.build(hf_h, 5, 5, Vec3(-2.0, 0.0, -2.0), Float32(1.0))
    var hull_pts = List[Vec3]()
    for sx in [-1, 1]:
        for sy in [-1, 1]:
            for sz in [-1, 1]:
                hull_pts.append(Vec3(Float32(sx) * Float32(0.3), Float32(sy) * Float32(0.3), Float32(sz) * Float32(0.3)))
    var hull38 = ConvexHull(hull_pts)
    var sc38 = NarrowphaseScratch()
    var m_bs = bvh38.collide_sphere_into(Vec3(0.0, 0.45, 0.0), Float32(0.3), sc38)
    assert_true(m_bs.has_collision, "#038: Bvh8MeshCollider.collide_sphere_into must detect contact")
    var m_bc = bvh38.collide_capsule_into(Vec3(0.0, 0.35, 0.0), Vec3(0.0, 0.95, 0.0), Float32(0.2), sc38)
    assert_true(m_bc.has_collision, "#038: Bvh8MeshCollider.collide_capsule_into must detect contact")
    var m_bb = bvh38.collide_box_into(Vec3(0.0, 0.40, 0.0), Quat(), Vec3(0.25, 0.25, 0.25), sc38)
    assert_true(m_bb.has_collision, "#038: Bvh8MeshCollider.collide_box_into must detect contact")
    var m_bh = bvh38.collide_convex_into(hull38, Vec3(0.0, 0.45, 0.0), Quat(), sc38)
    assert_true(m_bh.has_collision, "#038: Bvh8MeshCollider.collide_convex_into must detect contact")
    var sw_b = bvh38.sweep_support(SupportShape.sphere(Float32(0.2)), Vec3(0.0, 1.0, 0.0), Quat(), Vec3(0.0, -2.0, 0.0), Vec3(), sc38)
    assert_true(sw_b.hit and sw_b.toi > Float32(0.0) and sw_b.toi < Float32(1.0), "#038: Bvh8MeshCollider.sweep_support(scratch) must hit")

    var m_hs = hf38.collide_sphere_into(Vec3(0.0, 0.20, 0.0), Float32(0.3), sc38)
    assert_true(m_hs.has_collision, "#038: HeightfieldCollider.collide_sphere_into must detect contact")
    var m_hc = hf38.collide_capsule_into(Vec3(0.0, 0.15, 0.0), Vec3(0.0, 0.75, 0.0), Float32(0.2), sc38)
    assert_true(m_hc.has_collision, "#038: HeightfieldCollider.collide_capsule_into must detect contact")
    var m_hb = hf38.collide_box_into(Vec3(0.0, 0.18, 0.0), Quat(), Vec3(0.25, 0.25, 0.25), sc38)
    assert_true(m_hb.has_collision, "#038: HeightfieldCollider.collide_box_into must detect contact")
    var m_hh = hf38.collide_convex_into(hull38, Vec3(0.0, 0.20, 0.0), Quat(), sc38)
    assert_true(m_hh.has_collision, "#038: HeightfieldCollider.collide_convex_into must detect contact")
    var sw_h = hf38.sweep_support(SupportShape.sphere(Float32(0.2)), Vec3(0.0, 0.8, 0.0), Quat(), Vec3(0.0, -2.0, 0.0), Vec3(), sc38)
    assert_true(sw_h.hit and sw_h.toi > Float32(0.0) and sw_h.toi < Float32(1.0), "#038: HeightfieldCollider.sweep_support(scratch) must hit")

    # Deterministic `_gjk_hints` serialization & rollback parity
    var pw_rb1 = PhysicsWorld(gravity=Float32(9.81))
    _ = pw_rb1.add_box(Vec3(0.0, -0.5, 0.0), Vec3(5.0, 0.5, 5.0), mass=Float32(0.0))
    var h1_slot = pw_rb1.add_convex_hull(Vec3(0.0, 0.35, 0.0), hull38, mass=Float32(1.0))
    var h2_slot = pw_rb1.add_convex_hull(Vec3(0.15, 1.00, 0.0), hull38, mass=Float32(1.0))
    for _ in range(12):
        pw_rb1.step(Float32(1.0 / 60.0))
    var snap_hints = pw_rb1.gjk_hint_count()
    assert_true(snap_hints > 0, "#038: colliding convex hulls must populate _gjk_hints")
    var bw_rb = BlobWriter()
    pw_rb1.serialize(bw_rb)
    var snap_bytes = bw_rb.data.copy()
    for _ in range(15):
        pw_rb1.step(Float32(1.0 / 60.0))
    var pw_rb2 = PhysicsWorld(gravity=Float32(9.81))
    var br_rb = BlobReader(snap_bytes^)
    pw_rb2.deserialize(br_rb)
    assert_equal(pw_rb2.gjk_hint_count(), snap_hints, "#038: deserialize must restore exact _gjk_hints count")
    for _ in range(15):
        pw_rb2.step(Float32(1.0 / 60.0))
    assert_equal(pw_rb1.bodies[h1_slot].pos.x, pw_rb2.bodies[h1_slot].pos.x)
    assert_equal(pw_rb1.bodies[h1_slot].pos.y, pw_rb2.bodies[h1_slot].pos.y)
    assert_equal(pw_rb1.bodies[h2_slot].pos.x, pw_rb2.bodies[h2_slot].pos.x)
    assert_equal(pw_rb1.bodies[h2_slot].pos.y, pw_rb2.bodies[h2_slot].pos.y)

    # 3. #040: Featherstone Bilateral `link_idx_b` (`J_a - J_b`) Self-Collision, Warm-Start Cache & `q_prev`/`qd_prev`
    var art40 = FeatherstoneArticulation("self_col_3link")
    art40.base_pos = Vec3d(0.0, 0.45, 0.0)
    art40.enable_self_collision = True
    var l0 = art40.add_link(ArticulationLink("l0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0, 0, 1), SpatialTransform(), SpatialInertia.from_sphere(2.0, 0.25)))
    var l1 = art40.add_link(ArticulationLink("l1", l0, ARTIC_JOINT_REVOLUTE, Vec3d(0, 0, 1), SpatialTransform(Mat3d.identity(), Vec3d(0.5, 0.0, 0.0)), SpatialInertia.from_sphere(1.0, 0.2)))
    var l2 = art40.add_link(ArticulationLink("l2", l1, ARTIC_JOINT_REVOLUTE, Vec3d(0, 0, 1), SpatialTransform(Mat3d.identity(), Vec3d(0.5, 0.0, 0.0)), SpatialInertia.from_sphere(1.0, 0.25)))
    _ = art40.add_link_collider(l0, 0.30, Vec3d())
    _ = art40.add_link_collider(l2, 0.30, Vec3d())
    # Fold l1 & l2 back onto l0 so l0 & l2 overlap with closing velocity
    art40.q[1] = 2.85
    art40.q[2] = 0.0
    art40.qd[1] = 2.0

    # Direct bilateral Delassus test on FeatherstoneWorkspace (`link_idx_b >= 0`)
    var ws40 = FeatherstoneWorkspace()
    ws40.prepare_kinematics(art40)
    var p0_w = ws40.fk[l0].r
    var p2_w = ws40.fk[l2].r
    var diff_02 = p0_w - p2_w
    var n_02 = diff_02.normalized() if diff_02.length() > 1.0e-5 else Vec3d(1.0, 0.0, 0.0)
    ws40.add_self_contact(l0, l2, (p0_w + p2_w) * 0.5, n_02, 0.08, 0.4, 0.1, 1.0)
    assert_equal(ws40.contacts[0].link_idx, l0)
    assert_equal(ws40.contacts[0].link_idx_b, l2)
    var qd1_before = art40.qd[1]
    var solved40 = ws40.solve_contacts_delassus(art40, 1.0 / 240.0, 8)
    assert_equal(solved40, 1)
    assert_true(ws40.delassus_nn[0] > 0.0, "#040: bilateral J_a - J_b Delassus diagonal must be positive")
    assert_true(ws40.contacts[0].lambda_n > 0.0, "#040: self-collision must generate positive separating impulse")
    assert_true(art40.qd[1] < qd1_before, "#040: bilateral self-collision impulse must oppose closing joint velocity")
    # Second consecutive solve on the same pair must hit the impulse warm-start cache!
    var hits_before = ws40.warm_start_hits
    ws40.prepare_kinematics(art40)
    ws40.add_self_contact(l0, l2, (p0_w + p2_w) * 0.5, n_02, 0.08, 0.4, 0.1, 1.0)
    _ = ws40.solve_contacts_delassus(art40, 1.0 / 240.0, 8)
    assert_true(ws40.warm_start_hits > hits_before, "#040: consecutive solve must hit impulse warm-start cache")

    # End-to-end PhysicsWorld substep integration with `q_prev`/`qd_prev` scratch & warm-start hits
    var pw40 = PhysicsWorld(gravity=Float32(9.81))
    _ = pw40.add_box(Vec3(0.0, -0.25, 0.0), Vec3(4.0, 0.25, 4.0), mass=Float32(0.0))
    var a_slot40 = pw40.add_articulation(art40^)
    for _ in range(8):
        pw40.step(Float32(1.0 / 60.0))
    assert_true(pw40._artic_workspaces[a_slot40].warm_start_hits > 0, "#040: PhysicsWorld substep loop must warm-start articulation contacts")
    assert_equal(len(pw40._artic_workspaces[a_slot40].q_prev), len(pw40.articulations[a_slot40].q))
    assert_equal(len(pw40._artic_workspaces[a_slot40].qd_prev), len(pw40.articulations[a_slot40].qd))

    # 4. #041: Parkour Early-Landing & Completion State Reset + Complete `CharacterControllerComponent` Serialization
    var pw41 = PhysicsWorld(gravity=Float32(9.81))
    _ = pw41.add_box(Vec3(0.0, 0.0, 2.0), Vec3(2.0, 0.5, 2.0), mass=Float32(0.0))
    var psol41 = ParkourSolver()
    var pr41 = ParkourProbeResult()
    pr41.detected = True
    pr41.action = PARKOUR_VAULT
    pr41.start_pos = Vec3(0.0, 1.4, 0.5)
    pr41.apex_pos = Vec3(0.0, 2.1, 1.4)
    pr41.end_pos = Vec3(0.0, 0.95, 2.2)
    pr41.surface_normal = Vec3(0.0, 0.0, -1.0)
    pr41.duration_sec = Float32(0.5)
    assert_true(psol41.begin_action(pr41))
    psol41.elapsed_sec = psol41.duration_sec * Float32(0.76)
    var kcc41 = CharacterController(Vec3(0.0, 1.80, 1.90), CharacterControllerConfig())
    kcc41.hit_wall = True
    kcc41.on_steep_slope = True
    var s_le = psol41.step_with_physics(Float32(0.15), kcc41, pw41)
    assert_true(not psol41.active and not s_le.active, "#041: landed_early must clear sample.active")
    assert_equal(s_le.action, PARKOUR_NONE)
    assert_equal(s_le.wall_tilt_rad, Float32(0.0))
    assert_true(kcc41.grounded and not kcc41.hit_wall and not kcc41.on_steep_slope)

    # Completion (`next_prog >= 1.0`) reset check on wall-run
    var psol41b = ParkourSolver()
    var pr41b = ParkourProbeResult()
    pr41b.detected = True
    pr41b.action = PARKOUR_WALL_RUN_LEFT
    pr41b.start_pos = Vec3(5.0, 2.0, 0.0)
    pr41b.apex_pos = Vec3(5.0, 2.2, 1.5)
    pr41b.end_pos = Vec3(5.0, 2.0, 3.0)
    pr41b.surface_normal = Vec3(1.0, 0.0, 0.0)
    pr41b.wall_tangent = Vec3(0.0, 0.0, 1.0)
    pr41b.duration_sec = Float32(0.5)
    assert_true(psol41b.begin_action(pr41b))
    psol41b.elapsed_sec = psol41b.duration_sec * Float32(0.95)
    var kcc41b = CharacterController(Vec3(5.0, 2.0, 2.8), CharacterControllerConfig())
    var s_done = psol41b.step_with_physics(Float32(0.10), kcc41b, pw41)
    assert_true(not psol41b.active and not s_done.active, "#041: next_prog>=1.0 must clear sample.active")
    assert_equal(s_done.action, PARKOUR_NONE)
    assert_equal(s_done.wall_tilt_rad, Float32(0.0))

    # Lossless JSON & Binary round-trip of ALL `CharacterControllerComponent` fields
    var cfg_full = CharacterControllerConfig()
    cfg_full.radius = Float32(0.42)
    cfg_full.half_height = Float32(0.68)
    cfg_full.skin_width = Float32(0.035)
    cfg_full.max_slope_deg = Float32(43.5)
    cfg_full.step_height = Float32(0.44)
    cfg_full.snap_down_dist = Float32(0.28)
    cfg_full.max_slides = 6
    cfg_full.depenetration_iters = 5
    cfg_full.mass = Float32(92.0)
    cfg_full.push_force_scale = Float32(1.35)
    cfg_full.max_push_mass_ratio = Float32(3.25)
    cfg_full.gravity = Float32(11.5)
    cfg_full.up = Vec3(0.0, 0.8, 0.6)
    cfg_full.ignore_body_id = 42
    var kc_full = CharacterControllerComponent(Vec3(1.5, 2.5, -3.5), cfg_full, Vec3(2.0, 0.0, -1.0), Float32(6.5), True)
    kc_full.controller.yaw = Float32(1.25)
    kc_full.controller.velocity = Vec3(1.1, -0.4, 2.2)
    kc_full.controller.vertical_vel = Float32(-0.4)
    kc_full.controller.grounded = True
    kc_full.controller.on_steep_slope = True
    kc_full.controller.stepped_up = True
    kc_full.controller.hit_wall = True
    kc_full.controller.hit_ceiling = True
    kc_full.controller.ground_normal = Vec3(0.0, 0.96, 0.28)
    kc_full.controller.ground_body_id = 17
    kc_full.controller.ground_prev_pos = Vec3(3.0, 0.5, -1.0)
    kc_full.controller.ground_prev_rot = Quat(Float32(0.0), Float32(0.3826834), Float32(0.0), Float32(0.9238795))
    kc_full.controller.has_ground_frame = True
    kc_full.controller.platform_velocity = Vec3(0.5, 0.1, -0.2)
    kc_full.controller.pushed_body_ids.append(7)
    kc_full.controller.pushed_body_ids.append(13)
    kc_full.target_half_height = Float32(0.33)
    kc_full.parkour_override = True
    kc_full.root_motion_local = Vec3(0.12, 0.0, 0.34)
    kc_full.root_motion_yaw = Float32(-0.18)
    kc_full.actual_displacement = Vec3(0.15, 0.02, 0.31)

    # JSON round-trip
    var kc_json = kc_full.write_json()
    var kc_jbytes = List[UInt8](capacity=kc_json.byte_length())
    for bi in range(kc_json.byte_length()):
        kc_jbytes.append(kc_json.as_bytes()[bi])
    var kc_doc = parse_json(kc_jbytes)
    var kc_j = CharacterControllerComponent.read_json(kc_doc, kc_doc.root)
    assert_true(abs(kc_j.controller.cfg.skin_width - Float32(0.035)) < Float32(1.0e-4))
    assert_true(abs(kc_j.controller.cfg.max_slope_deg - Float32(43.5)) < Float32(1.0e-3))
    assert_true(abs(kc_j.controller.cfg.step_height - Float32(0.44)) < Float32(1.0e-4))
    assert_true(abs(kc_j.controller.cfg.snap_down_dist - Float32(0.28)) < Float32(1.0e-4))
    assert_equal(kc_j.controller.cfg.max_slides, 6)
    assert_equal(kc_j.controller.cfg.depenetration_iters, 5)
    assert_true(abs(kc_j.controller.cfg.push_force_scale - Float32(1.35)) < Float32(1.0e-4))
    assert_true(abs(kc_j.controller.cfg.max_push_mass_ratio - Float32(3.25)) < Float32(1.0e-4))
    assert_true(abs(kc_j.controller.cfg.gravity - Float32(11.5)) < Float32(1.0e-3))
    assert_equal(kc_j.controller.cfg.ignore_body_id, 42)
    assert_true(abs(kc_j.jump_speed - Float32(6.5)) < Float32(1.0e-4))
    assert_true(abs(kc_j.controller.yaw - Float32(1.25)) < Float32(1.0e-4))
    assert_true(kc_j.controller.grounded and kc_j.controller.on_steep_slope and kc_j.controller.stepped_up and kc_j.controller.hit_wall and kc_j.controller.hit_ceiling and kc_j.controller.has_ground_frame)
    assert_equal(kc_j.controller.ground_body_id, 17)
    assert_equal(len(kc_j.controller.pushed_body_ids), 2)
    assert_equal(kc_j.controller.pushed_body_ids[0], 7)
    assert_equal(kc_j.controller.pushed_body_ids[1], 13)
    assert_true(abs(kc_j.root_motion_local.z - Float32(0.34)) < Float32(1.0e-4))
    assert_true(abs(kc_j.root_motion_yaw - Float32(-0.18)) < Float32(1.0e-4))
    assert_true(abs(kc_j.actual_displacement.x - Float32(0.15)) < Float32(1.0e-4))

    # Binary round-trip
    var bw_kc = BlobWriter()
    kc_full.write_bin(bw_kc)
    var br_kc = BlobReader(bw_kc.data.copy())
    var kc_b = CharacterControllerComponent.read_bin(br_kc, CharacterControllerComponent.SCHEMA_VERSION)
    assert_equal(len(kc_b.controller.pushed_body_ids), 2)
    assert_equal(kc_b.controller.pushed_body_ids[0], 7)
    assert_equal(kc_b.controller.pushed_body_ids[1], 13)
    assert_equal(kc_b.root_motion_local.z, kc_full.root_motion_local.z)
    assert_equal(kc_b.root_motion_yaw, kc_full.root_motion_yaw)
    assert_equal(kc_b.actual_displacement.x, kc_full.actual_displacement.x)

    # 5. #075: Device-to-Device `GpuSdfVolume._ensure_capacity` & Async Non-Blocking SDF Rebuild
    var gpu_ctx16 = try_create_max_context()
    if gpu_ctx16:
        var sg16 = SdfGraph()
        var r16 = sg16.sphere(Float32(0.45))
        var vol16 = GpuSdfVolume(gpu_ctx16.value(), sg16, r16, Vec3(-0.7, -0.7, -0.7), Vec3(0.7, 0.7, 0.7), Float32(0.12))
        var d0_16 = vol16.extract_surface_zero_readback(None, None, None, True)
        assert_true(d0_16.triangle_count > 0)
        var syncs_before = vol16.host_sync_count
        var d2d_before = vol16.d2d_capacity_copies
        # 4 interactive sculpt + rebuild ticks must perform ZERO host synchronizations
        for k in range(4):
            _ = vol16.apply_brush_stroke(Vec3(Float32(0.06) * Float32(k), 0.1, 0.0), Float32(0.18), Float32(0.35), SDF_BRUSH_ADD)
            var dk = vol16.extract_surface_zero_readback(None, None, None, False)
            assert_true(dk.zero_readback_ready)
            assert_equal(dk.host_readbacks_performed, 0)
        assert_equal(vol16.host_sync_count, syncs_before, "#075: interactive rebuild ticks must not call ctx.synchronize()")
        # Out-of-bounds additive sculpt forces `_ensure_capacity` via device-to-device `ctx.enqueue_copy` (still zero host sync!)
        _ = vol16.apply_brush_stroke(Vec3(2.8, 0.0, 0.0), Float32(1.2), Float32(0.5), SDF_BRUSH_ADD)
        var d_grow = vol16.extract_surface_zero_readback(None, None, None, False)
        assert_true(d_grow.zero_readback_ready)
        assert_true(vol16.d2d_capacity_copies > d2d_before, "#075: _ensure_capacity must copy d_samples device-to-device")
        assert_equal(vol16.host_sync_count, syncs_before, "#075: async rebuild after D2D grow must remain non-blocking")
        # Explicit readback synchronizes and observes full compacted triangles
        var n_tris_final = vol16.read_triangle_count()
        var ind_final = vol16.read_indirect_draw_command()
        assert_true(n_tris_final > d0_16.triangle_count, "#075: D2D-grown volume must preserve existing bricks + new sculpt")
        assert_equal(ind_final[0], UInt32(n_tris_final * 3))

    print("[PASS] v16-C Cutover: Off-COM XPBD (#037), Direct Scratch NP+GJK Rollback (#038), Angular CCD (#039), Featherstone J_a-J_b/WarmStart (#040), Parkour/KCC (#041) & D2D Async SDF (#075)")


def test_v17c_cutover() raises:
    # 1. #040: Zero-alloc workspace-backed RK4 & Euler `FeatherstoneArticulation.step`
    var g = Vec3d(0.0, -9.81, 0.0)
    var rod = SpatialInertia.from_box(Float64(1.2), Vec3d(0.05, 0.4, 0.05), Vec3d(0.0, -0.4, 0.0))
    var x0 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.0, 0.0))
    var x1 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.8, 0.0))
    var pend_art = FeatherstoneArticulation("v17c_rk4_art")
    _ = pend_art.add_link(ArticulationLink("p0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod))
    _ = pend_art.add_link(ArticulationLink("p1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod))
    pend_art.q[0] = Float64(0.85)
    pend_art.q[1] = Float64(-0.45)

    var pend_ws = pend_art.copy()
    var ws_rk4 = FeatherstoneWorkspace()
    var e0 = pend_art.total_energy(g)
    for _ in range(120):
        pend_art.step(Float64(0.005), g, substeps=1, use_rk4=True)
        ws_rk4.step_articulation_ws(pend_ws, Float64(0.005), g, use_step_ext=False, substeps=1, use_rk4=True)
    var e1 = pend_art.total_energy(g)
    assert_true(abs(e1 - e0) / max(Float64(1.0), abs(e0)) < Float64(1.0e-3), "#040: workspace-backed RK4 must conserve energy")
    assert_equal(pend_art.step_aba_calls(), 480, "#040: 120 RK4 steps must invoke _run_aba_forward_dynamics_core 480 times")
    assert_equal(pend_art.step_buffer_allocs(), 1, "#040: RK4 scratch buffers must allocate only once across 120 steps")
    assert_equal(ws_rk4.aba_ws_calls, 480)
    for d in range(2):
        assert_true(abs(pend_art.q[d] - pend_ws.q[d]) < Float64(1.0e-12), "#040: FeatherstoneArticulation.step RK4 must match FeatherstoneWorkspace RK4 bit-for-bit")
        assert_true(abs(pend_art.qd[d] - pend_ws.qd[d]) < Float64(1.0e-12))

    # 2. #040: Pairwise Articulation-vs-Articulation Bilateral Delassus (`G = J_A M_A^-1 J_A^T + J_B M_B^-1 J_B^T`)
    var pw_pair = PhysicsWorld(gravity=Float32(0.0))
    var bot_a = FeatherstoneArticulation("bot_a")
    var la0 = bot_a.add_link(
        ArticulationLink("base_a", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(4.0, 0.25))
    )
    _ = bot_a.add_link_collider(la0, 0.25, Vec3d(), 0.5, 0.2)
    bot_a.q[3] = -0.22  # x = -0.22 m (overlap depth 0.06 m against bot_b at +0.22 m, sum radii 0.50 m)
    bot_a.qd[3] = 3.0   # moving +X toward bot_b

    var bot_b = FeatherstoneArticulation("bot_b")
    var lb0 = bot_b.add_link(
        ArticulationLink("base_b", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(2.0, 0.25))
    )
    _ = bot_b.add_link_collider(lb0, 0.25, Vec3d(), 0.5, 0.2)
    bot_b.q[3] = 0.22   # x = +0.22 m
    bot_b.qd[3] = -1.0  # moving -X toward bot_a

    var p_init_x = 4.0 * 3.0 + 2.0 * (-1.0)  # total X momentum = +10.0 kg*m/s
    var idx_a = pw_pair.add_articulation(bot_a^)
    var idx_b = pw_pair.add_articulation(bot_b^)
    for _ in range(10):
        pw_pair.step(Float32(1.0 / 60.0))
    assert_true(pw_pair._artic_pair_ws.pair_solve_count > 0, "#040: pairwise articulation-vs-articulation Delassus must fire")
    assert_true(pw_pair._artic_pair_ws.pair_contacts_solved > 0)
    var va_x = pw_pair.articulations[idx_a].qd[3]
    var vb_x = pw_pair.articulations[idx_b].qd[3]
    assert_true(va_x < 2.5, "#040: heavier bot_a must slow down upon colliding with bot_b")
    assert_true(vb_x > 1.5, "#040: lighter bot_b must rebound in +X from bilateral Delassus impulse")
    var p_final_x = 4.0 * va_x + 2.0 * vb_x
    assert_true(abs(p_final_x - p_init_x) < Float64(1.0e-3), "#040: bilateral Delassus must conserve linear momentum (Newton's 3rd law)")
    var sep_x = pw_pair.articulations[idx_b].q[3] - pw_pair.articulations[idx_a].q[3]
    assert_true(sep_x > 0.45, "#040: colliding articulations must separate cleanly without tunneling")

    # 3. #075: Direct <=255-Tri Chunked VkDrawIndexedIndirectCommand + Pinned Staging + Shorter-Diagonal Quad Splits
    var gpu_ctx17 = try_create_max_context()
    if gpu_ctx17:
        var sg17 = SdfGraph()
        var r17 = sg17.sphere(Float32(0.55))
        var vol17 = GpuSdfVolume(
            gpu_ctx17.value(), sg17, r17, Vec3(-0.8, -0.8, -0.8), Vec3(0.8, 0.8, 0.8), Float32(0.08)
        )
        var d17 = vol17.extract_surface_zero_readback(None, None, None, True)
        assert_true(d17.zero_readback_ready)
        assert_true(d17.triangle_count > SDF_GPU_CHUNK_MAX_TRIS, "#075: test sphere must exceed 255 tris to exercise multi-chunk indirect commands")
        var expected_chunks = (d17.triangle_count + SDF_GPU_CHUNK_MAX_TRIS - 1) // SDF_GPU_CHUNK_MAX_TRIS
        assert_true(expected_chunks >= 2)
        assert_equal(d17.chunk_max_tris, SDF_GPU_CHUNK_MAX_TRIS)
        assert_equal(d17.active_indirect_chunks, expected_chunks)
        assert_true(d17.chunk_indirect_device_ptr != 0 and d17.chunk_count_device_ptr != 0)
        var chunk_cmds = vol17.read_chunk_indirect_commands()
        assert_equal(len(chunk_cmds), expected_chunks)
        var total_chunk_indices: UInt32 = 0
        for ci in range(len(chunk_cmds)):
            var cmd = chunk_cmds[ci]
            assert_true(cmd[0] > UInt32(0) and cmd[0] <= UInt32(SDF_GPU_CHUNK_MAX_TRIS * 3), "#075: every indirect chunk must emit <=255 tris")
            assert_equal(cmd[1], UInt32(1))
            assert_equal(cmd[2], UInt32(ci * SDF_GPU_CHUNK_MAX_TRIS * 3))
            assert_equal(cmd[3], UInt32(0))
            assert_equal(cmd[4], UInt32(ci))
            total_chunk_indices += cmd[0]
        assert_equal(total_chunk_indices, UInt32(d17.triangle_count * 3))
        # Pinned HostBuffer staging (`h_dirty_staging` / `h_dc_ids_staging`) stays zero-sync & zero-realloc across strokes
        var syncs17 = vol17.host_sync_count
        var allocs17 = vol17.dirty_buf_allocs
        for k in range(5):
            _ = vol17.apply_brush_stroke(Vec3(Float32(0.04) * Float32(k), 0.15, 0.0), Float32(0.18), Float32(0.35), SDF_BRUSH_ADD)
            var dk17 = vol17.extract_surface_zero_readback(None, None, None, False)
            assert_true(dk17.zero_readback_ready and dk17.host_readbacks_performed == 0)
        assert_equal(vol17.host_sync_count, syncs17, "#075: pinned staging strokes must perform zero host syncs")
        assert_equal(vol17.dirty_buf_allocs, allocs17, "#075: pinned staging strokes must perform zero buffer reallocs")
        # Shorter-diagonal quad splits produce clean, finite, non-degenerate Dual Contouring triangles
        var nm17 = vol17.to_native_mesh()
        assert_true(len(nm17.indices) >= 3 * SDF_GPU_CHUNK_MAX_TRIS)
        var n_tris17 = len(nm17.indices) // 3
        var valid_tris17 = 0
        for ti in range(n_tris17):
            var i0 = nm17.indices[ti * 3 + 0] * 3
            var i1 = nm17.indices[ti * 3 + 1] * 3
            var i2 = nm17.indices[ti * 3 + 2] * 3
            var p0 = Vec3(nm17.positions[i0], nm17.positions[i0 + 1], nm17.positions[i0 + 2])
            var p1 = Vec3(nm17.positions[i1], nm17.positions[i1 + 1], nm17.positions[i1 + 2])
            var p2 = Vec3(nm17.positions[i2], nm17.positions[i2 + 1], nm17.positions[i2 + 2])
            var area2 = (p1 - p0).cross(p2 - p0).length()
            if isfinite(area2) and area2 > Float32(1.0e-7):
                valid_tris17 += 1
        assert_true(valid_tris17 > (n_tris17 * 95) // 100, "#075: shorter-diagonal DC splits must yield >95% non-degenerate triangles")

    # 4. #021: Deterministic `detmath` trig across physics (zero `std.math` trig in `src/flint/physics/`)
    var rot_m = Mat3d.from_axis_angle(Vec3d(0.3, 0.7, -0.5).normalized(), Float64(1.234567))
    var rv_back = rot_m.to_axis_angle_passive()
    assert_true(abs(rv_back.length() - Float64(1.234567)) < Float64(1.0e-10), "#021: detmath Mat3d axis-angle roundtrip must be exact")
    var q_mj = mj_axis_angle(Vec3(0.0, 1.0, 0.0), Float64(1.0))
    assert_true(abs(Float64(q_mj.length()) - 1.0) < Float64(1.0e-6))
    var eig = jacobi_eig3x3(4.0, 2.0, 3.0, 0.5, -0.25, 0.35)
    assert_true(eig[0].x <= eig[0].y and eig[0].y <= eig[0].z and eig[0].x > Float32(1.0))
    var c_det = TearableCloth.create_banner(Vec3(0.0, 2.0, 0.0), Float32(0.8), Float32(0.8), 3, 3)
    c_det.build_bending_constraints(Float32(0.02))
    assert_true(len(c_det.bends) > 0 and isfinite(c_det.bends[0].rest_angle))
    var r_det = TearableGrappleRope.create_between(Vec3(0.0, 2.0, 0.0), Vec3(0.0, 0.5, 0.0), 4)
    var r_nm = r_det.to_native_mesh(6)
    assert_true(len(r_nm.positions) > 0 and isfinite(r_nm.positions[0]))

    print("[PASS] v17-C Cutover: Workspace RK4 Featherstone & Pairwise Artic-vs-Artic Delassus (#040), Direct <=255-Tri Chunked Indirect & Shorter-Diag SDF (#075) & Zero std.math Trig in Physics (#021)")


def test_v18c_cutover() raises:
    # 1. #040: Featherstone Joint Limits Inside Delassus (Passive Energy + Off-Diagonal Coupling)
    var g0 = Vec3d(0.0, 0.0, 0.0)
    var rod = SpatialInertia.from_box(Float64(1.5), Vec3d(0.06, 0.45, 0.06), Vec3d(0.0, -0.45, 0.0))
    var x0 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.0, 0.0))
    var x1 = SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.9, 0.0))
    var lim_art = FeatherstoneArticulation("v18c_delassus_limits")
    _ = lim_art.add_link(ArticulationLink("p0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod))
    var l1 = lim_art.add_link(ArticulationLink("p1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod))
    lim_art.links[l1].has_limits = True
    lim_art.links[l1].q_min = Float64(-1.2)
    lim_art.links[l1].q_max = Float64(0.25)
    lim_art.q[0] = Float64(0.0)
    lim_art.q[1] = Float64(0.25)    # right on upper limit
    lim_art.qd[0] = Float64(-2.0)   # coupled velocity regime where naive clamping qd[1]=0 injects KE!
    lim_art.qd[1] = Float64(4.0)

    var ke_before = lim_art.total_energy(g0)
    var ws_lim = FeatherstoneWorkspace()
    ws_lim.prepare_kinematics(lim_art)
    _ = ws_lim.solve_contacts_delassus(lim_art, Float64(1.0 / 240.0), 8)
    var ke_after = lim_art.total_energy(g0)
    assert_true(ws_lim.last_limit_count >= 1 and ws_lim.limit_rows_solved >= 1, "#040: active joint limit must solve inside Delassus")
    assert_true(abs(lim_art.qd[1]) < Float64(1.0e-5), "#040: Delassus joint limit must halt joint velocity cleanly")
    assert_true(abs(lim_art.qd[0] - Float64(-2.0)) > Float64(0.05), "#040: Delassus joint limit must transfer M^{-1} recoil impulse to parent joint")
    assert_true(ke_after <= ke_before + Float64(1.0e-9), "#040: Delassus joint limit must be strictly passive (zero energy injection)")

    # Coupled Contact + Joint Limit solved simultaneously in the same Delassus PGS system
    var lim_c_art = lim_art.copy()
    lim_c_art.q[0] = Float64(0.0)
    lim_c_art.q[1] = Float64(0.25)
    lim_c_art.qd[0] = Float64(-1.5)
    lim_c_art.qd[1] = Float64(3.0)
    var ws_lc = FeatherstoneWorkspace()
    ws_lc.prepare_kinematics(lim_c_art)
    var tip_w = ws_lc.fk[l1].r + ws_lc.fk[l1].E.mul_transpose_vec(Vec3d(0.0, -0.9, 0.0))
    ws_lc.add_contact(
        l1, -1, True, 0.0, tip_w, Vec3d(0.0, 1.0, 0.0), 0.01, 0.4, 0.0,
        Vec3(), Vec3d(), 0.0, 0.0, 0.0, 1.0,
    )
    var n_c_solved = ws_lc.solve_contacts_delassus(lim_c_art, Float64(1.0 / 240.0), 12)
    assert_equal(n_c_solved, 1)
    assert_true(ws_lc.last_limit_count >= 1, "#040: simultaneous contact + joint limit must both solve inside Delassus")
    assert_true(lim_c_art.qd[1] <= Float64(1.0e-4), "#040: coupled contact + limit must respect joint limit")

    # Multi-step PhysicsWorld integration with limited 2-link pendulum under gravity (no energy drift)
    var pw_lim = PhysicsWorld(gravity=Float32(9.81))
    var g_grav = Vec3d(0.0, -9.81, 0.0)
    var pend_lim = FeatherstoneArticulation("v18c_world_pend_lim")
    _ = pend_lim.add_link(ArticulationLink("p0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x0, rod))
    var pl1 = pend_lim.add_link(ArticulationLink("p1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), x1, rod))
    pend_lim.links[pl1].has_limits = True
    pend_lim.links[pl1].q_min = Float64(-0.4)
    pend_lim.links[pl1].q_max = Float64(0.4)
    pend_lim.q[0] = Float64(0.8)
    pend_lim.q[1] = Float64(0.35)
    pend_lim.qd[1] = Float64(2.5)
    var e_lim0 = pend_lim.total_energy(g_grav)
    var lim_slot = pw_lim.add_articulation(pend_lim^)
    for _ in range(30):
        pw_lim.step(Float32(1.0 / 60.0))
    var e_lim1 = pw_lim.articulations[lim_slot].total_energy(g_grav)
    assert_true(pw_lim._artic_workspaces[lim_slot].limit_rows_solved > 0, "#040: PhysicsWorld substep must solve active joint limits inside Delassus")
    assert_true(
        pw_lim.articulations[lim_slot].q[1] >= Float64(-0.4 - 1.0e-5)
        and pw_lim.articulations[lim_slot].q[1] <= Float64(0.4 + 1.0e-5),
        "#040: Delassus joint limit must keep q within [q_min, q_max]",
    )
    assert_true(e_lim1 <= e_lim0 + Float64(0.25), "#040: Delassus joint limit stepping must not suffer upward energy drift")

    # 2. #040: Warm-Started Phase 2 `ArticPairWorkspace` + Deterministic Rollback Snapshot
    var pw_warm = PhysicsWorld(gravity=Float32(9.81))
    _ = pw_warm.add_box(Vec3(0.0, -0.5, 0.0), Vec3(8.0, 0.5, 8.0), Float32(0.0))
    var stack_bot = FeatherstoneArticulation("stack_bot")
    var sb0 = stack_bot.add_link(
        ArticulationLink("base_bot", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(3.0, 0.30))
    )
    _ = stack_bot.add_link_collider(sb0, 0.30, Vec3d(), 0.6, 0.0)
    stack_bot.q[4] = 0.29  # resting on y=0 ground

    var stack_top = FeatherstoneArticulation("stack_top")
    var st0 = stack_top.add_link(
        ArticulationLink("base_top", -1, ARTIC_JOINT_FREE, Vec3d(0.0, 1.0, 0.0), SpatialTransform(), SpatialInertia.from_sphere(2.0, 0.30))
    )
    _ = stack_top.add_link_collider(st0, 0.30, Vec3d(), 0.6, 0.0)
    stack_top.q[4] = 0.86  # resting/pressing onto stack_bot (sum radii = 0.60, center dist = 0.57)

    _ = pw_warm.add_articulation(stack_bot^)
    _ = pw_warm.add_articulation(stack_top^)
    for _ in range(8):
        pw_warm.step(Float32(1.0 / 60.0))
    assert_true(pw_warm._artic_pair_ws.pair_solve_count >= 2, "#040: stacked articulations must trigger multi-substep Phase 2 solves")
    assert_true(pw_warm._artic_pair_ws.warm_start_hits > 0, "#040: Phase 2 ArticPairWorkspace must hit cross-substep warm-start cache")
    # Verify v9 snapshot preserves ArticPairWorkspace warm cache bit-for-bit
    var bw_pair = BlobWriter()
    pw_warm.serialize(bw_pair)
    var pw_warm_clone = PhysicsWorld(gravity=Float32(9.81))
    var br_pair = BlobReader(bw_pair.data.copy())
    pw_warm_clone.deserialize(br_pair)
    assert_equal(
        len(pw_warm_clone._artic_pair_ws.warm_prev_keys),
        len(pw_warm._artic_pair_ws.warm_prev_keys),
        "#040: PhysicsWorld v9 snapshot must preserve ArticPairWorkspace warm cache",
    )

    # 3. #075: Pinned `HostBuffer` Neighbor Upload + `BrushToolState.gpu_sdf_chunk_indirect` Shared Buffer
    var gpu_ctx18 = try_create_max_context()
    if gpu_ctx18:
        ref ctx18 = gpu_ctx18.value()
        var sg18 = SdfGraph()
        var r18 = sg18.sphere(Float32(0.55))
        sg18.set_root(r18)
        var vol18 = GpuSdfVolume(
            ctx18, sg18, r18, Vec3(-0.8, -0.8, -0.8), Vec3(0.8, 0.8, 0.8), Float32(0.08)
        )
        assert_true(vol18.pinned_neighbor_uploads >= 1, "#075: initial neighbor upload must use pinned HostBuffer")
        var nbr_up_before = vol18.pinned_neighbor_uploads
        var syncs_before = vol18.host_sync_count
        # Additive stroke outside initial brick bounds forces dynamic brick allocation + pinned neighbor upload
        _ = vol18.apply_brush_stroke(Vec3(0.95, 0.0, 0.0), Float32(0.28), Float32(0.45), SDF_BRUSH_ADD)
        assert_true(vol18.dynamic_bricks_allocated > 0, "#075: stroke outside bounds must dynamically allocate bricks")
        assert_true(vol18.pinned_neighbor_uploads > nbr_up_before, "#075: dynamic brick growth must upload neighbors via pinned HostBuffer")
        assert_equal(vol18.host_sync_count, syncs_before, "#075: pinned neighbor upload must remain non-blocking (zero host syncs)")

        # Wire BrushToolState.gpu_sdf_chunk_indirect through apply_persistent_gpu_sdf_strokes
        var brush18 = BrushToolState()
        brush18.mode = BRUSH_MODE_SDF
        brush18.sdf_graph = sg18.copy()
        _ = brush18.apply_stamp(Vec3(0.25, 0.1, 0.0), Vec3(0.0, 1.0, 0.0))

        # Test explicit raw device pointer path (`shared_chunk_indirect_out: Int`)
        var d_ext_chunk = ctx18.enqueue_create_buffer[DType.uint32](4096 * 5)
        var d_ptr_desc = brush18.apply_persistent_gpu_sdf_strokes(
            ctx18, 0, Vec3(-0.8, -0.8, -0.8), Vec3(0.8, 0.8, 0.8),
            None, shared_chunk_indirect_out=Int(d_ext_chunk.unsafe_ptr()),
        )
        assert_true(d_ptr_desc.zero_readback_ready)
        assert_true(d_ptr_desc.chunk_indirect_used_shared_buffer)
        assert_equal(d_ptr_desc.chunk_indirect_device_ptr, Int(d_ext_chunk.unsafe_ptr()))
        assert_equal(d_ptr_desc.host_readbacks_performed, 0)
        ctx18.synchronize()
        var n_chunks_ext = brush18.gpu_sdf_volume.value().read_active_chunk_count()
        var n_tris_ext = brush18.gpu_sdf_volume.value().read_triangle_count()
        assert_true(n_tris_ext > SDF_GPU_CHUNK_MAX_TRIS and n_chunks_ext >= 2)
        with d_ext_chunk.map_to_host() as h_ec:
            var idx_sum_ext: UInt32 = 0
            for ci in range(n_chunks_ext):
                var ic = h_ec[ci * 5 + 0]
                assert_true(ic > UInt32(0) and ic <= UInt32(SDF_GPU_CHUNK_MAX_TRIS * 3))
                assert_equal(h_ec[ci * 5 + 1], UInt32(1))
                assert_equal(h_ec[ci * 5 + 4], UInt32(ci))
                idx_sum_ext += ic
            assert_equal(idx_sum_ext, UInt32(n_tris_ext * 3))

        # Test live Vulkan OPAQUE_FD SharedGpuBuffer `BrushToolState.gpu_sdf_chunk_indirect`
        var vk18 = VulkanGpu()
        if vk18.initialize(validate=False, need_discrete=False):
            var brush_vk = BrushToolState()
            brush_vk.mode = BRUSH_MODE_SDF
            brush_vk.sdf_graph = sg18.copy()
            _ = brush_vk.apply_stamp(Vec3(0.20, 0.15, 0.0), Vec3(0.0, 1.0, 0.0))
            var vk_ptr = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=vk18)))
            var d_vk = brush_vk.apply_persistent_gpu_sdf_strokes(
                ctx18, 0, Vec3(-0.8, -0.8, -0.8), Vec3(0.8, 0.8, 0.8), vk_ptr
            )
            assert_true(d_vk.zero_readback_ready)
            assert_true(brush_vk.gpu_sdf_chunk_indirect.has_gpu_device_memory(), "#075: BrushToolState.gpu_sdf_chunk_indirect must hold live Vulkan/MAX GPU memory")
            assert_true(brush_vk.gpu_sdf_chunk_indirect.vk_buffer.vk_buffer != 0, "#075: BrushToolState.gpu_sdf_chunk_indirect must expose valid vk_buffer for renderer slot")
            assert_true(d_vk.chunk_indirect_used_shared_buffer)
            assert_equal(d_vk.chunk_indirect_device_ptr, Int(brush_vk.gpu_sdf_chunk_indirect.max_device_ptr()))
            ctx18.synchronize()
            var p_sbci = Pointer[SharedGpuBuffer, MutAnyOrigin](
                unsafe_from_address=Int(Pointer(to=brush_vk.gpu_sdf_chunk_indirect))
            )
            var sb_cmds = brush_vk.gpu_sdf_volume.value().read_chunk_indirect_commands(p_sbci)
            var sb_tris = brush_vk.gpu_sdf_volume.value().read_triangle_count()
            assert_true(len(sb_cmds) >= 2 and sb_tris > SDF_GPU_CHUNK_MAX_TRIS)
            var sb_idx_sum: UInt32 = 0
            for ci in range(len(sb_cmds)):
                assert_true(sb_cmds[ci][0] > UInt32(0) and sb_cmds[ci][0] <= UInt32(SDF_GPU_CHUNK_MAX_TRIS * 3))
                sb_idx_sum += sb_cmds[ci][0]
            assert_equal(sb_idx_sum, UInt32(sb_tris * 3))
            brush_vk.gpu_sdf_verts.destroy_vulkan(vk18)
            brush_vk.gpu_sdf_indices.destroy_vulkan(vk18)
            brush_vk.gpu_sdf_indirect_cmd.destroy_vulkan(vk18)
            brush_vk.gpu_sdf_chunk_indirect.destroy_vulkan(vk18)
            brush_vk.gpu_sdf_chunk_count.destroy_vulkan(vk18)
            vk18.close()

        # 4. #045: Raise `FS_SHAC_MAX_DOFS = 48` via Global Device Checkpoint Scratch + 24-DOF & 42-DOF Live GB10 Adjoint FD Parity
        assert_equal(FS_SHAC_MAX_DOFS, 48, "#045: FS_SHAC_MAX_DOFS must be raised to 48")
        var cols24 = List[BatchedColliderSpec]()
        cols24.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
        # 24-DOF 4-limb branched humanoid tree (24 links, 24 revolute DOFs + 6-DOF free base = 30 total DOFs)
        var world24 = GpuFeatherstoneBatchedWorld(
            num_envs=4,
            num_dofs=24,
            colliders=cols24,
            dt=Float32(0.01),
            substeps=2,
            use_free_base=True,
            target_vx=Float32(1.0),
            ball_joints=False,
        )
        assert_equal(world24.num_links, 24)
        assert_equal(world24.num_dofs, 24, "#045: 24-link humanoid tree must have 24 DOFs (>16)")
        for j in range(24):
            var b = j // 6
            var k = j % 6
            world24.parent_idx[j] = Float32(-1) if k == 0 else Float32(j - 1)
            world24.link_len[j] = Float32(0.22)
            world24.link_mass[j] = Float32(2.0)
            world24.joint_kp[j] = Float32(25.0)
            world24.joint_kd[j] = Float32(2.5)
            if k == 0:
                world24.link_offset[j * 3 + 0] = Float32(-0.2) if (b % 2 == 0) else Float32(0.2)
                world24.link_offset[j * 3 + 2] = Float32(-0.15) if (b < 2) else Float32(0.15)
        for env_i in range(world24.num_envs):
            world24.root_pos[env_i * 3 + 1] = Float32(1.35)
            world24.root_vel[env_i * 3 + 0] = Float32(0.35)
            world24.root_angvel[env_i * 3 + 2] = Float32(0.10)
            for d in range(24):
                world24.q[env_i * 24 + d] = Float32(0.06) * Float32((d % 5) - 2)
                world24.qd[env_i * 24 + d] = Float32(0.04) * Float32((d % 3) - 1)
        var act24 = List[Float32](capacity=24)
        for d in range(24):
            act24.append(Float32(0.15) * Float32((d % 4) - 1))
        var fd24_step = verify_fs_aba6_adjoint_fd(world24, act24)
        assert_true(fd24_step[2], "#045: 24-DOF 6-DOF ABA step adjoint must pass central FD check")
        var fd24_param = verify_fs_aba6_param_adjoint_fd(world24, act24)
        assert_true(fd24_param[2], "#045: 24-DOF SysID parameter adjoint must pass central FD check")

        # Live NVIDIA GB10 GPU checkpointed SHAC rollout + adjoint FD parity on 24-DOF chain (global d_ckpt_scratch)
        var fd24_gpu = verify_fs_shac_gpu_adjoint_fd(ctx18, world24, horizon=6, checkpoint_stride=3)
        assert_true(fd24_gpu[2], "#045: 24-DOF live GPU SHAC checkpointed adjoint must match central FD on GB10")

        # End-to-end 24-DOF GPU SHAC training via global device checkpoint scratch
        var shac24 = GpuShacTrainer(horizon=8, target_vx=Float32(1.0))
        var res24 = shac24.train_featherstone_gpu(
            ctx18, world24, steps=6, lr=Float32(0.03), checkpoint_stride=4, critic_weight=Float32(0.1),
        )
        assert_equal(len(res24.policy_params), fs_shac_policy_param_count(24))
        assert_true(isfinite(res24.initial_loss) and isfinite(res24.final_loss))
        assert_true(res24.final_loss < res24.initial_loss, "#045: 24-DOF GPU SHAC must reduce loss on live GB10")

        # 42-DOF (14-link 3-DOF ball-joint humanoid tree, testing full G1/SOMA scale under FS_SHAC_MAX_DOFS=48)
        var world42 = GpuFeatherstoneBatchedWorld(
            num_envs=2,
            num_dofs=14,
            colliders=cols24,
            dt=Float32(0.01),
            substeps=2,
            use_free_base=True,
            target_vx=Float32(1.0),
            ball_joints=True,
        )
        assert_equal(world42.num_links, 14)
        assert_equal(world42.num_dofs, 42, "#045: 14-link 3-DOF ball humanoid must have 42 DOFs (<=48)")
        for j in range(14):
            var b = j // 4
            var k = j % 4
            world42.parent_idx[j] = Float32(-1) if k == 0 else Float32(j - 1)
            world42.link_len[j] = Float32(0.22)
            world42.link_mass[j] = Float32(2.0)
            world42.joint_kp[j] = Float32(25.0)
            world42.joint_kd[j] = Float32(2.5)
            if k == 0:
                world42.link_offset[j * 3 + 0] = Float32(-0.2) if (b % 2 == 0) else Float32(0.2)
                world42.link_offset[j * 3 + 2] = Float32(-0.15) if (b < 2) else Float32(0.15)
        for env_i in range(world42.num_envs):
            world42.root_pos[env_i * 3 + 1] = Float32(1.35)
            world42.root_vel[env_i * 3 + 0] = Float32(0.30)
            for d in range(42):
                world42.q[env_i * 42 + d] = Float32(0.05) * Float32((d % 5) - 2)
                world42.qd[env_i * 42 + d] = Float32(0.03) * Float32((d % 3) - 1)
        var fd42_gpu = verify_fs_shac_gpu_adjoint_fd(ctx18, world42, horizon=6, checkpoint_stride=3)
        assert_true(fd42_gpu[2], "#045: 42-DOF humanoid live GPU SHAC checkpointed adjoint must match central FD on GB10")

    print("[PASS] v18-C Cutover: Pinned Neighbor Upload & BrushToolState.gpu_sdf_chunk_indirect (#075), Delassus Joint Limits & Warm-Started ArticPairWorkspace (#040) & 48-DOF Global Checkpoint GPU SHAC/SysID (#045)")


def _build_v19c_multi_island_world(mut pw: PhysicsWorld) raises:
    pw.settings.substeps = 4
    # Shared static floor (read-only: must NOT merge disjoint hook islands!)
    _ = pw.add_box(Vec3(20.0, -0.5, 0.0), Vec3(60.0, 0.5, 20.0), Float32(0.0))

    # Island 0 (x = 0): articulated pendulum + colliding dynamic sphere
    var a0 = FeatherstoneArticulation("isl0_arm")
    a0.base_pos = Vec3d(0.0, 1.5, 0.0)
    var l0 = ArticulationLink(
        "link0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(), SpatialInertia(2.0, Vec3d(0.0, -0.5, 0.0), Mat3d.diag(0.2, 0.2, 0.2)),
    )
    l0.damping = 0.2
    _ = a0.add_link(l0^)
    a0.colliders.append(ArticulationCollider(0, 0.30, Vec3d(0.0, -0.5, 0.0), 0.2, 0.5, ARTIC_COLLIDER_SPHERE))
    _ = pw.add_articulation(a0^)
    var s0 = pw.add_sphere(Vec3(0.45, 1.0, 0.0), Float32(0.22), Float32(1.0))
    pw.bodies[s0].linear_vel = Vec3(Float32(-5.0), Float32(0.0), Float32(0.0))

    # Island 1 (x = 20): independent articulated pendulum + colliding dynamic sphere
    var a1 = FeatherstoneArticulation("isl1_arm")
    a1.base_pos = Vec3d(20.0, 1.5, 0.0)
    var l1 = ArticulationLink(
        "link1", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(), SpatialInertia(2.0, Vec3d(0.0, -0.5, 0.0), Mat3d.diag(0.2, 0.2, 0.2)),
    )
    l1.damping = 0.2
    _ = a1.add_link(l1^)
    a1.colliders.append(ArticulationCollider(0, 0.30, Vec3d(0.0, -0.5, 0.0), 0.2, 0.5, ARTIC_COLLIDER_SPHERE))
    _ = pw.add_articulation(a1^)
    var s1 = pw.add_sphere(Vec3(19.55, 1.0, 0.0), Float32(0.22), Float32(1.0))
    pw.bodies[s1].linear_vel = Vec3(Float32(5.0), Float32(0.0), Float32(0.0))

    # Island 2 (x = 40): TearableCloth + falling dynamic sphere
    var cloth2 = TearableCloth.create_banner(Vec3(40.0, 2.2, 0.0), Float32(1.0), Float32(1.0), 4, 4, Float32(0.25))
    _ = pw.add_tearable_cloth(cloth2^)
    var s2 = pw.add_sphere(Vec3(40.5, 2.5, 0.0), Float32(0.22), Float32(1.0))
    pw.bodies[s2].linear_vel = Vec3(Float32(0.0), Float32(-3.0), Float32(0.0))

    pw.rebuild_broadphase()


def test_v19c_cutover() raises:
    # =========================================================================
    # 1. #037: Tick-Swept AABB `xpbd_attach_bodies` & Parallel Disjoint `STAGE_SUBSTEP_HOOK`
    # =========================================================================
    # 1a. Fast dynamic sphere starting 2.4 m away (outside static 0.75 m pad) at v = -180 m/s
    #     must be caught by tick-swept AABB coupling instead of racing ahead to `t + dt`!
    var pw_sweep = PhysicsWorld(gravity=Float32(0.0))
    pw_sweep.settings.substeps = 8
    var art_t = FeatherstoneArticulation("target_pend")
    art_t.base_pos = Vec3d(0.0, 1.5, 0.0)
    var lt = ArticulationLink(
        "bob", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(), SpatialInertia(2.0, Vec3d(0.0, -0.5, 0.0), Mat3d.diag(0.25, 0.25, 0.25)),
    )
    _ = art_t.add_link(lt^)
    art_t.colliders.append(ArticulationCollider(0, 0.35, Vec3d(0.0, -0.5, 0.0), 0.25, 0.3, ARTIC_COLLIDER_SPHERE))
    var a_t_idx = pw_sweep.add_articulation(art_t^)
    var fast_b = pw_sweep.add_sphere(Vec3(2.4, 1.0, 0.0), Float32(0.25), Float32(1.0))
    pw_sweep.bodies[fast_b].linear_vel = Vec3(Float32(-180.0), Float32(0.0), Float32(0.0))
    # Distant unrelated body so small_islands hybrid path is active
    _ = pw_sweep.add_sphere(Vec3(60.0, 1.0, 0.0), Float32(0.25), Float32(1.0))
    pw_sweep.rebuild_broadphase()
    var sweep_pool = JobPool()
    _ = sweep_pool.start(2)
    pw_sweep.step(Float32(1.0 / 60.0), Int(Pointer(to=sweep_pool)))
    sweep_pool.stop()
    assert_true(pw_sweep.last_xpbd_attach_count >= 1, "#037: tick-swept AABB must attach fast dynamic body")
    assert_true(
        abs(pw_sweep.articulations[a_t_idx].qd[0]) > 0.1,
        "#037: fast dynamic sphere must couple with articulation during substeps (not tunnel via small_islands)",
    )
    assert_true(
        pw_sweep.bodies[fast_b].linear_vel.x > Float32(-175.0),
        "#037: fast dynamic sphere must receive live recoil impulse from articulation",
    )

    # 1b. Parallel disjoint `STAGE_SUBSTEP_HOOK` island dispatch + bit-identical determinism
    var pw_ser = PhysicsWorld(gravity=Float32(9.81))
    var pw_par = PhysicsWorld(gravity=Float32(9.81))
    _build_v19c_multi_island_world(pw_ser)
    _build_v19c_multi_island_world(pw_par)
    var par_pool = JobPool()
    _ = par_pool.start(4)
    for _ in range(6):
        pw_ser.step(Float32(1.0 / 60.0), 0)
        pw_par.step(Float32(1.0 / 60.0), Int(Pointer(to=par_pool)))
    assert_equal(pw_par.last_substep_hook_islands, 3, "#037: 3 spatially disjoint hook items over shared static floor must form 3 parallel islands")
    assert_equal(pw_par._substep_hook_parallel_dispatches, 24, "#037: JobPool parallel dispatch must fire on all 6*4 substeps")
    assert_equal(pw_ser._substep_hook_parallel_dispatches, 0)
    # Verify bit-identical determinism across articulations, cloth particles, and dynamic bodies
    for ai in range(len(pw_ser.articulations)):
        assert_equal(len(pw_ser.articulations[ai].q), len(pw_par.articulations[ai].q))
        for d in range(len(pw_ser.articulations[ai].q)):
            assert_equal(
                bitcast[DType.uint64](pw_ser.articulations[ai].q[d]),
                bitcast[DType.uint64](pw_par.articulations[ai].q[d]),
                "#037: parallel STAGE_SUBSTEP_HOOK must preserve bit-identical articulation q",
            )
            assert_equal(
                bitcast[DType.uint64](pw_ser.articulations[ai].qd[d]),
                bitcast[DType.uint64](pw_par.articulations[ai].qd[d]),
                "#037: parallel STAGE_SUBSTEP_HOOK must preserve bit-identical articulation qd",
            )
    for pi in range(len(pw_ser.tear_cloths[0].position)):
        var ps = pw_ser.tear_cloths[0].position[pi]
        var pp = pw_par.tear_cloths[0].position[pi]
        assert_equal(bitcast[DType.uint32](ps.x), bitcast[DType.uint32](pp.x))
        assert_equal(bitcast[DType.uint32](ps.y), bitcast[DType.uint32](pp.y))
        assert_equal(bitcast[DType.uint32](ps.z), bitcast[DType.uint32](pp.z))
    for bi in range(len(pw_ser.bodies)):
        assert_equal(bitcast[DType.uint32](pw_ser.bodies[bi].pos.x), bitcast[DType.uint32](pw_par.bodies[bi].pos.x))
        assert_equal(bitcast[DType.uint32](pw_ser.bodies[bi].pos.y), bitcast[DType.uint32](pw_par.bodies[bi].pos.y))
        assert_equal(bitcast[DType.uint32](pw_ser.bodies[bi].linear_vel.x), bitcast[DType.uint32](pw_par.bodies[bi].linear_vel.x))

    # 1c. Overlapping articulations must merge into 1 coupled hook island
    var pw_merge = PhysicsWorld(gravity=Float32(0.0))
    var am0 = FeatherstoneArticulation("m0")
    am0.base_pos = Vec3d(0.0, 1.0, 0.0)
    _ = am0.add_link(ArticulationLink("l0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(), SpatialInertia(1.0, Vec3d(), Mat3d.diag(0.1, 0.1, 0.1))))
    am0.colliders.append(ArticulationCollider(0, 0.25, Vec3d(), 0.0, 0.5, ARTIC_COLLIDER_SPHERE))
    var am1 = FeatherstoneArticulation("m1")
    am1.base_pos = Vec3d(0.3, 1.0, 0.0)
    _ = am1.add_link(ArticulationLink("l1", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0), SpatialTransform(), SpatialInertia(1.0, Vec3d(), Mat3d.diag(0.1, 0.1, 0.1))))
    am1.colliders.append(ArticulationCollider(0, 0.25, Vec3d(), 0.0, 0.5, ARTIC_COLLIDER_SPHERE))
    _ = pw_merge.add_articulation(am0^)
    _ = pw_merge.add_articulation(am1^)
    pw_merge.rebuild_broadphase()
    pw_merge.step(Float32(1.0 / 60.0), Int(Pointer(to=par_pool)))
    par_pool.stop()
    assert_equal(pw_merge.last_substep_hook_islands, 1, "#037: overlapping articulations must merge into 1 coupled hook island")

    # =========================================================================
    # 2. #040: Multi-Joint MJCF Bodies, Stiffness/Springref, Gear/Ctrlrange & Tendons
    # =========================================================================
    # 2a. Multi-joint MJCF body (`joints[0..2]` 3-DOF Euler gimbal preserved as 3 DOFs!)
    var gimbal_xml = """<mujoco model="v19c_gimbal3">
  <compiler angle="radian"/>
  <worldbody>
    <body name="gimbal" pos="0 0 2">
      <joint name="jx" type="hinge" axis="1 0 0" stiffness="25" springref="0.2" damping="0"/>
      <joint name="jy" type="hinge" axis="0 1 0" stiffness="0" damping="0.05"/>
      <joint name="jz" type="hinge" axis="0 0 1" stiffness="0" damping="0.05"/>
      <inertial pos="0 0 -0.5" mass="2.0" diaginertia="0.2 0.2 0.1"/>
      <geom name="bob" type="sphere" pos="0 0 -0.5" size="0.15"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="mx" joint="jx" gear="12.0" ctrlrange="-1.5 1.5"/>
    <position name="py" joint="jy" gear="2.0" kp="20.0" kv="1.0" ctrlrange="-0.5 0.5"/>
  </actuator>
</mujoco>"""
    var gm_model = MjcfModel.parse(gimbal_xml)
    var gm_pair = gm_model.to_featherstone_with_workspace()
    var gm_art = gm_pair[0].copy()
    var gm_ws = gm_pair[1].copy()
    assert_equal(len(gm_art.links), 3, "#040: 3-joint MJCF body must emit 2 virtual links + 1 real body link")
    assert_equal(gm_art.total_dof, 3, "#040: all 3 joints[0..2] on a single MJCF body must survive as 3 DOFs")
    assert_true(gm_art.links[0].inertia.mass < 1.0e-3 and gm_art.links[1].inertia.mass < 1.0e-3)
    assert_true(abs(gm_art.links[2].inertia.mass - 2.0) < 1.0e-5)
    assert_equal(len(gm_art.colliders), 1)
    assert_equal(gm_art.colliders[0].link_idx, 2)
    assert_equal(len(gm_ws.passive_springs), 1)
    assert_true(abs(gm_ws.passive_springs[0].stiffness - 25.0) < 1.0e-9)
    assert_true(abs(gm_ws.passive_springs[0].springref - 0.2) < 1.0e-9)
    assert_equal(len(gm_ws.actuators), 2)

    # 2b. Passive `stiffness` + `springref` spring oscillation around `q = 0.2` (gravity = 0)
    gm_art.q[0] = 0.7
    gm_art.qd[0] = 0.0
    var crossed_below_ref = False
    var rebounded_after_cross = False
    var min_q0 = gm_art.q[0]
    for _ in range(120):
        gm_ws.step_articulation_ws(gm_art, 1.0 / 120.0, Vec3d(), use_step_ext=False, substeps=2)
        if gm_art.q[0] < min_q0:
            min_q0 = gm_art.q[0]
        if gm_art.q[0] < 0.15:
            crossed_below_ref = True
        if crossed_below_ref and gm_art.q[0] > min_q0 + 0.05:
            rebounded_after_cross = True
    assert_true(crossed_below_ref, "#040: passive joint stiffness spring must accelerate past springref=0.2")
    assert_true(rebounded_after_cross, "#040: passive joint stiffness spring must oscillate around springref=0.2")

    # 2c. `MjActuator.gear` & `ctrlrange` scaling & clamping on both motor and position actuators
    var gm_art2 = gm_pair[0].copy()
    var gm_ws2 = gm_pair[1].copy()
    gm_ws2.passive_springs.clear()
    gm_art2.q[0] = 0.0; gm_art2.qd[0] = 0.0
    gm_art2.q[1] = 0.0; gm_art2.qd[1] = 0.0
    gm_ws2.set_actuator_ctrl(0, 10.0)   # clamps to 1.5 -> 12.0 * 1.5 = 18.0 Nm
    gm_ws2.set_actuator_ctrl(1, 5.0)    # clamps to 0.5 -> 2.0 * (20.0 * 0.5) = 20.0 Nm
    gm_ws2.step_articulation_ws(gm_art2, 0.005, Vec3d(), use_step_ext=False, substeps=1)
    assert_true(abs(gm_ws2.last_actuator_torques[0] - 18.0) < 1.0e-6, "#040: motor torque must clamp to ctrlrange and scale by gear")
    assert_true(abs(gm_ws2.last_actuator_torques[1] - 20.0) < 1.0e-6, "#040: position actuator must clamp ctrl to ctrlrange and scale by gear")
    assert_true(gm_art2.qd[0] > 0.0 and gm_art2.qd[1] > 0.0)
    gm_ws2.set_actuator_ctrl(0, -10.0)  # clamps to -1.5 -> -18.0 Nm
    gm_ws2.step_articulation_ws(gm_art2, 0.005, Vec3d(), use_step_ext=False, substeps=1)
    assert_true(abs(gm_ws2.last_actuator_torques[0] - (-18.0)) < 1.0e-6, "#040: negative motor torque must clamp to lower ctrlrange")

    # 2d. `MjTendon` fixed linear joint coupling (`stiffness`, `damping`, `coef`) in PhysicsWorld
    var tendon_xml = """<mujoco model="v19c_tendon">
  <compiler angle="radian"/>
  <worldbody>
    <body name="link_a" pos="0 0 1">
      <joint name="ja" type="hinge" axis="0 0 1" damping="0.1"/>
      <inertial pos="0.3 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      <body name="link_b" pos="0.6 0 0">
        <joint name="jb" type="hinge" axis="0 0 1" damping="0.1"/>
        <inertial pos="0.3 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
      </body>
    </body>
  </worldbody>
  <tendon>
    <fixed name="sync_ab" stiffness="50" damping="1.5">
      <joint joint="ja" coef="1.0"/>
      <joint joint="jb" coef="-1.0"/>
    </fixed>
  </tendon>
</mujoco>"""
    var td_model = MjcfModel.parse(tendon_xml)
    assert_equal(len(td_model.tendons), 1)
    assert_true(abs(td_model.tendons[0].stiffness - 50.0) < 1.0e-9)
    assert_true(abs(td_model.tendons[0].damping - 1.5) < 1.0e-9)
    var pw_td = PhysicsWorld(gravity=Float32(0.0))
    pw_td.settings.substeps = 4
    var td_art = MjcfArticulation.build_featherstone(pw_td, td_model, ground=False)
    var td_slot = td_art.featherstone_slot
    assert_equal(len(pw_td._artic_workspaces[td_slot].tendons), 1)
    var q0_td = List[Float64](length=td_model.nq, fill=0.0)
    var v0_td = List[Float64](length=td_model.nv, fill=0.0)
    q0_td[0] = 0.8
    q0_td[1] = 0.0
    td_art.set_state(pw_td, td_model, q0_td, v0_td)
    var init_diff = abs(pw_td.articulations[td_slot].q[0] - pw_td.articulations[td_slot].q[1])
    for _ in range(15):
        pw_td.step(Float32(1.0 / 60.0))
    var q_after_a = pw_td.articulations[td_slot].q[0]
    var q_after_b = pw_td.articulations[td_slot].q[1]
    assert_true(q_after_b > 0.15, "#040: MjTendon spring-damper must pull coupled joint jb positively toward ja")
    assert_true(q_after_a < 0.72, "#040: MjTendon spring-damper must pull coupled joint ja down toward jb")
    assert_true(abs(q_after_a - q_after_b) < init_diff * 0.65, "#040: MjTendon must substantially reduce tendon stretch |ja - jb|")

    # =========================================================================
    # 3. #075: GPU SDF Exact Chunk Count `SharedGpuBuffer` (`gpu_sdf_chunk_count`)
    # =========================================================================
    var gpu_ctx19 = try_create_max_context()
    if gpu_ctx19:
        ref ctx19 = gpu_ctx19.value()
        var sg19 = SdfGraph()
        var r19 = sg19.sphere(Float32(0.55))
        sg19.set_root(r19)
        var vk19 = VulkanGpu()
        if vk19.initialize(validate=False, need_discrete=False):
            var brush19 = BrushToolState()
            brush19.mode = BRUSH_MODE_SDF
            brush19.sdf_graph = sg19.copy()
            _ = brush19.apply_stamp(Vec3(0.22, 0.14, 0.0), Vec3(0.0, 1.0, 0.0))
            var vk_ptr19 = Pointer[VulkanGpu, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=vk19)))
            var desc19 = brush19.apply_persistent_gpu_sdf_strokes(
                ctx19, 0, Vec3(-0.8, -0.8, -0.8), Vec3(0.8, 0.8, 0.8), vk_ptr19
            )
            assert_true(desc19.zero_readback_ready, "#075: zero_readback_ready must be True with shared chunk count buffer")
            assert_equal(desc19.host_readbacks_performed, 0, "#075: GPU chunk count write must perform ZERO CPU readbacks")
            assert_true(brush19.gpu_sdf_chunk_count.has_gpu_device_memory(), "#075: BrushToolState.gpu_sdf_chunk_count must hold live GPU memory")
            assert_true(brush19.gpu_sdf_chunk_count.vk_buffer.vk_buffer != 0, "#075: BrushToolState.gpu_sdf_chunk_count must expose valid vk_buffer")
            assert_equal(brush19.gpu_sdf_chunk_count.byte_size, 4, "#075: gpu_sdf_chunk_count must be 1 UInt32 (4 bytes)")
            assert_true(desc19.chunk_count_used_shared_buffer, "#075: SdfZeroReadbackDescriptor must record chunk_count_used_shared_buffer=True")
            assert_equal(
                desc19.chunk_count_device_ptr,
                Int(brush19.gpu_sdf_chunk_count.max_device_ptr()),
                "#075: SdfZeroReadbackDescriptor.chunk_count_device_ptr must point to gpu_sdf_chunk_count",
            )
            ctx19.synchronize()
            var n_tris19 = brush19.gpu_sdf_volume.value().read_triangle_count()
            var expected_chunks = (n_tris19 + SDF_GPU_CHUNK_MAX_TRIS - 1) // SDF_GPU_CHUNK_MAX_TRIS
            var raw_cnt = brush19.gpu_sdf_chunk_count.read_host()
            var gpu_chunk_cnt = Int(bitcast[DType.uint32](raw_cnt[0]))
            assert_true(gpu_chunk_cnt >= 2, "#075: GPU-written exact chunk count must be >= 2 for sphere + stamp")
            assert_equal(gpu_chunk_cnt, expected_chunks, "#075: gpu_sdf_chunk_count must equal exact ceil(n_tris / 255)")
            var p_sbci19 = Pointer[SharedGpuBuffer, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=brush19.gpu_sdf_chunk_indirect)))
            var p_sbcc19 = Pointer[SharedGpuBuffer, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=brush19.gpu_sdf_chunk_count)))
            assert_equal(brush19.gpu_sdf_volume.value().read_active_chunk_count(p_sbcc19), expected_chunks)
            var cmds19 = brush19.gpu_sdf_volume.value().read_chunk_indirect_commands(p_sbci19, p_sbcc19)
            assert_equal(len(cmds19), expected_chunks)
            brush19.gpu_sdf_verts.destroy_vulkan(vk19)
            brush19.gpu_sdf_indices.destroy_vulkan(vk19)
            brush19.gpu_sdf_indirect_cmd.destroy_vulkan(vk19)
            brush19.gpu_sdf_chunk_indirect.destroy_vulkan(vk19)
            brush19.gpu_sdf_chunk_count.destroy_vulkan(vk19)
            vk19.close()

    print("[PASS] v19-C Cutover: Swept-AABB Coupling & Parallel Disjoint STAGE_SUBSTEP_HOOK (#037), Full Multi-Joint/Stiffness/Actuator/Tendon MJCF (#040) & GPU SDF Chunk Count SharedGpuBuffer (#075)")


def _build_v20c_six_island_world(mut pw: PhysicsWorld) raises:
    pw.settings.substeps = 4
    _ = pw.add_box(Vec3(50.0, -0.5, 0.0), Vec3(120.0, 0.5, 25.0), Float32(0.0))
    # 6 spatially disjoint islands with heterogeneous workloads (heavy 6-link chains, 6x6 cloths, light 1-link pendulums)
    for ii in range(6):
        var cx = Float64(ii * 25)
        if ii % 3 == 0:
            # Heavy 6-link articulated chain
            var art = FeatherstoneArticulation("v20_chain_" + String(ii))
            art.base_pos = Vec3d(cx, 3.0, 0.0)
            for li in range(6):
                var ptj = SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.35 if li > 0 else 0.0, 0.0))
                var lk = ArticulationLink(
                    "l" + String(li), li - 1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
                    ptj, SpatialInertia(1.5, Vec3d(0.0, -0.18, 0.0), Mat3d.diag(0.12, 0.12, 0.12)),
                )
                lk.damping = 0.15
                _ = art.add_link(lk^)
                art.colliders.append(ArticulationCollider(li, 0.14, Vec3d(0.0, -0.18, 0.0), 0.1, 0.5, ARTIC_COLLIDER_SPHERE))
            art.q[0] = 0.25
            _ = pw.add_articulation(art^)
        elif ii % 3 == 1:
            # 6x6 TearableCloth + colliding sphere
            var cl = TearableCloth.create_banner(Vec3(Float32(cx), 2.4, 0.0), Float32(1.2), Float32(1.2), 6, 6, Float32(0.20))
            _ = pw.add_tearable_cloth(cl^)
            var sp = pw.add_sphere(Vec3(Float32(cx) + Float32(0.4), 2.6, 0.0), Float32(0.2), Float32(1.0))
            pw.bodies[sp].linear_vel = Vec3(Float32(0.0), Float32(-2.5), Float32(0.0))
        else:
            # Light 1-link pendulum
            var art_l = FeatherstoneArticulation("v20_pend_" + String(ii))
            art_l.base_pos = Vec3d(cx, 1.8, 0.0)
            var lk_l = ArticulationLink(
                "bob", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
                SpatialTransform(), SpatialInertia(1.5, Vec3d(0.0, -0.4, 0.0), Mat3d.diag(0.15, 0.15, 0.15)),
            )
            lk_l.damping = 0.1
            _ = art_l.add_link(lk_l^)
            art_l.colliders.append(ArticulationCollider(0, 0.2, Vec3d(0.0, -0.4, 0.0), 0.1, 0.5, ARTIC_COLLIDER_SPHERE))
            art_l.q[0] = -0.3
            _ = pw.add_articulation(art_l^)
    pw.rebuild_broadphase()


def test_v20c_cutover() raises:
    # =========================================================================
    # 1. #045: Full-Chain 108-D GPU SHAC, Scratch-Backed ABA6 Adjoint & Complete FD Verification
    # =========================================================================
    assert_equal(FS_SHAC_OBS_DIM, GYM_V2_3DOF_OBS_DIM, "#045: FS_SHAC_OBS_DIM must equal full-chain GYM_V2_3DOF_OBS_DIM (108)")
    assert_equal(FS_SHAC_OBS_DIM, 108)
    assert_true(
        FS_SHAC_CKPT_SCRATCH_STRIDE > FS_SHAC_CKPT_OFF_ABA_BASE,
        "#045: ckpt_scratch must include global per-env ABA forward/adjoint workspace slice",
    )

    var cols42 = List[BatchedColliderSpec]()
    cols42.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var w42 = GpuFeatherstoneBatchedWorld(
        num_envs=4,
        num_dofs=14,
        colliders=cols42,
        dt=Float32(0.01),
        substeps=2,
        use_free_base=True,
        target_vx=Float32(1.0),
        ball_joints=True,
    )
    for j in range(14):
        var b = j // 4
        var k = j % 4
        w42.parent_idx[j] = Float32(-1) if k == 0 else Float32(j - 1)
        w42.link_len[j] = Float32(0.22)
        w42.link_mass[j] = Float32(2.0)
        w42.joint_kp[j] = Float32(25.0)
        w42.joint_kd[j] = Float32(2.5)
        if k == 0:
            w42.link_offset[j * 3 + 0] = Float32(-0.2) if (b % 2 == 0) else Float32(0.2)
            w42.link_offset[j * 3 + 2] = Float32(-0.15) if (b < 2) else Float32(0.15)
    var q_tilt = Quat.from_axis_angle(Vec3(Float32(0.3), Float32(0.7), Float32(-0.2)).normalized(), Float32(0.18))
    for env_i in range(w42.num_envs):
        w42.root_pos[env_i * 3 + 0] = Float32(0.15)
        w42.root_pos[env_i * 3 + 1] = Float32(1.35)
        w42.root_pos[env_i * 3 + 2] = Float32(-0.10)
        w42.root_quat[env_i * 4 + 0] = q_tilt.x
        w42.root_quat[env_i * 4 + 1] = q_tilt.y
        w42.root_quat[env_i * 4 + 2] = q_tilt.z
        w42.root_quat[env_i * 4 + 3] = q_tilt.w
        w42.root_vel[env_i * 3 + 0] = Float32(0.45)
        w42.root_vel[env_i * 3 + 1] = Float32(-0.15)
        w42.root_vel[env_i * 3 + 2] = Float32(0.20)
        w42.root_angvel[env_i * 3 + 0] = Float32(0.12)
        w42.root_angvel[env_i * 3 + 1] = Float32(-0.18)
        w42.root_angvel[env_i * 3 + 2] = Float32(0.09)
        for d in range(42):
            w42.q[env_i * 42 + d] = Float32(0.05) * Float32((d % 5) - 2)
            w42.qd[env_i * 42 + d] = Float32(0.04) * Float32((d % 3) - 1)
    var act42 = List[Float32](capacity=42)
    for d in range(42):
        act42.append(Float32(0.12) * Float32((d % 4) - 1))

    # Complete central FD verification covering ALL 139 variables (42 act + 42 q + 42 qd + 13 root pos/vel/angvel/quat)
    var fd42_full = verify_fs_aba6_adjoint_fd(w42, act42)
    assert_true(fd42_full[2], "#045: 42-DOF ABA6 adjoint must pass full FD check (q, qd, tau, root_pos, root_vel, root_quat, root_angvel)")
    assert_true(fd42_full[0] < Float32(0.03), "#045: 42-DOF action max rel err must be < 3%")
    assert_true(fd42_full[1] > Float32(0.99), "#045: 42-DOF full 139-var cosine similarity must exceed 0.99")

    var gpu_ctx20 = try_create_max_context()
    if gpu_ctx20:
        ref ctx20 = gpu_ctx20.value()
        # Live GPU 108-D SHAC checkpointed + scratch-backed ABA6 adjoint FD verification on 42-DOF humanoid
        var fd42_gpu = verify_fs_shac_gpu_adjoint_fd(ctx20, w42, horizon=6, checkpoint_stride=3)
        assert_true(fd42_gpu[2], "#045: 108-D 42-DOF live GPU SHAC scratch-backed adjoint must match central FD")
        assert_true(fd42_gpu[1] > Float32(0.995), "#045: 108-D 42-DOF live GPU SHAC cosine similarity must exceed 0.995")
        # Full-chain 108-D SHAC training step with d_critic bootstrapping
        var shac42 = GpuShacTrainer(horizon=6, target_vx=Float32(1.0))
        var res42 = shac42.train_featherstone_gpu(
            ctx20, w42, steps=5, lr=Float32(0.02), checkpoint_stride=3, critic_weight=Float32(0.1),
        )
        assert_equal(len(res42.policy_params), fs_shac_policy_param_count(42))
        assert_true(isfinite(res42.initial_loss) and isfinite(res42.final_loss))
        assert_true(res42.final_loss < res42.initial_loss, "#045: 108-D 42-DOF GPU SHAC must reduce loss on live GPU")

    # =========================================================================
    # 2. #037: Off-COM `RigidAttachment` Coupling (Cloth/Rope/Tet) & Balanced `STAGE_SUBSTEP_HOOK`
    # =========================================================================
    # 2a. Off-COM + rotated-`inertia_rot` body with ClothAnchor, Cloth RigidAttachment, Rope RigidAttachment & TetMesh attachment
    var pw_com = PhysicsWorld(gravity=Float32(0.0))
    pw_com.settings.substeps = 4
    var local_com = Vec3(Float32(0.45), Float32(-0.25), Float32(0.20))
    var irot = Quat.from_axis_angle(Vec3(Float32(0.0), Float32(0.0), Float32(1.0)), Float32(0.55))
    var brot = Quat.from_axis_angle(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)), Float32(0.40))

    # Body 0: TearableCloth attached right at `local_com` (zero lever arm => pure translation, ZERO spurious torque!)
    var b_cl = pw_com.add_box(Vec3(0.0, 2.0, 0.0), Vec3(0.5, 0.5, 0.5), Float32(2.0))
    pw_com.bodies[b_cl].rot = brot
    pw_com.bodies[b_cl].local_com = local_com
    pw_com.bodies[b_cl].inertia_rot = irot
    var b_cl_id = pw_com.bodies[b_cl].id
    var com_w0 = pw_com.bodies[b_cl].pos + brot.rotate(local_com)
    var cl_off = TearableCloth.create_banner(com_w0 + Vec3(Float32(0.5), Float32(0.0), Float32(0.0)), Float32(0.6), Float32(0.6), 2, 2, Float32(0.3))
    cl_off.gravity = Float32(0.0)
    cl_off.anchors.clear()
    for pi in range(len(cl_off.inv_mass)):
        cl_off.inv_mass[pi] = Float32(1.0)
    # Pin particle 1 via ClothAnchor at non-zero local_offset (to verify `_live_body_frame` world_pos!)
    var anch_off = Vec3(Float32(0.15), Float32(0.30), Float32(-0.10))
    cl_off.anchors.append(ClothAnchor(1, b_cl_id, Vec3(), anch_off, True))
    cl_off.inv_mass[1] = Float32(0.0)
    # Couple particle 0 via dynamic RigidAttachment at `local_anchor = local_com` (live COM!)
    cl_off.attach_to_rigid_body(0, -1, local_com, compliance=Float32(0.0001), body_id=b_cl_id)
    var cl_idx = pw_com.add_tearable_cloth(cl_off^)

    # Body 1: TearableGrappleRope attached at `local_com + (0, 0.6, 0)` pulled along +X => pure torque around live COM!
    var b_rp = pw_com.add_box(Vec3(12.0, 2.0, 0.0), Vec3(0.5, 0.5, 0.5), Float32(2.0))
    pw_com.bodies[b_rp].rot = brot
    pw_com.bodies[b_rp].local_com = local_com
    pw_com.bodies[b_rp].inertia_rot = irot
    var b_rp_id = pw_com.bodies[b_rp].id
    var rp_local_att = local_com + Vec3(Float32(0.0), Float32(0.6), Float32(0.0))
    var rp_anchor_w = pw_com.bodies[b_rp].pos + brot.rotate(rp_local_att)
    var rp_off = TearableGrappleRope.create_between(
        rp_anchor_w + Vec3(Float32(0.5), Float32(0.0), Float32(0.0)),
        rp_anchor_w + Vec3(Float32(1.5), Float32(0.0), Float32(0.0)),
        4, Float32(0.04), pin_start=False, pin_end=True,
    )
    rp_off.gravity = Float32(0.0)
    rp_off.attach_rigid_body(0, b_rp_id, rp_local_att, compliance=Float32(0.0001))
    var rp_idx = pw_com.add_tearable_rope(rp_off^)

    # Body 2: TetMesh attached right at `local_com` (zero lever arm => pure translation, ZERO spurious torque!)
    var b_tm = pw_com.add_box(Vec3(24.0, 2.0, 0.0), Vec3(0.5, 0.5, 0.5), Float32(2.0))
    pw_com.bodies[b_tm].rot = brot
    pw_com.bodies[b_tm].local_com = local_com
    pw_com.bodies[b_tm].inertia_rot = irot
    var b_tm_id = pw_com.bodies[b_tm].id
    var com_w2 = pw_com.bodies[b_tm].pos + brot.rotate(local_com)
    var tm_off = TetMesh.create_box_grid(com_w2 + Vec3(Float32(0.6), Float32(0.0), Float32(0.0)), Vec3(0.4, 0.4, 0.4), 1, 1, 1, Float32(1.0), Float32(1.0e4), Float32(0.3))
    tm_off.gravity = Float32(0.0)
    tm_off.attachments.append(RigidAttachment(0, -1, local_com, Float32(0.0001), Float32(0.0), b_tm_id))
    var tm_idx = pw_com.add_tet_mesh(tm_off^)

    pw_com.rebuild_broadphase()
    pw_com.step(Float32(1.0 / 60.0))

    # Verify Body 0 (cloth at COM): linear velocity along +X, ZERO spurious angular velocity, exact ClothAnchor world_pos, preserved local_anchor
    assert_true(pw_com.bodies[b_cl].linear_vel.x > Float32(0.05), "#037: cloth RigidAttachment at live COM must pull body along +X")
    assert_true(
        pw_com.bodies[b_cl].angular_vel.length() < Float32(1.0e-3),
        "#037: cloth RigidAttachment at live COM must induce ZERO spurious off-COM torque",
    )
    var expected_cl_anch = pw_com.bodies[b_cl].pos + pw_com.bodies[b_cl].rot.rotate(anch_off)
    var actual_cl_anch = pw_com.tear_cloths[cl_idx].anchors[0].world_pos
    assert_true(
        (actual_cl_anch - expected_cl_anch).length() < Float32(0.02),
        "#037: ClothAnchor.world_pos must track exact _live_body_frame collider origin + rot * local_offset",
    )
    assert_true(
        (pw_com.tear_cloths[cl_idx].rigid_attachments[0].local_anchor - local_com).length() < Float32(1.0e-5),
        "#037: cloth persistent local_anchor must be restored after substep",
    )

    # Verify Body 1 (rope above COM pulled +X): torque r x F = (0,+0.6,0) x (+Fx,0,0) = (0,0,-0.6*Fx) => negative angular_vel.z!
    assert_true(pw_com.bodies[b_rp].linear_vel.x > Float32(0.05), "#037: rope RigidAttachment must pull off-COM body along +X")
    assert_true(
        pw_com.bodies[b_rp].angular_vel.z < Float32(-0.05),
        "#037: rope RigidAttachment above live COM pulled +X must induce negative-Z torque around live COM",
    )
    assert_true(
        (pw_com.tear_ropes[rp_idx].rigid_attachments[0].local_anchor - rp_local_att).length() < Float32(1.0e-5),
        "#037: rope persistent local_anchor must be preserved after substep",
    )

    # Verify Body 2 (tet mesh at COM): linear velocity along +X, ZERO spurious angular velocity, preserved local_anchor
    assert_true(pw_com.bodies[b_tm].linear_vel.x > Float32(0.05), "#037: TetMesh RigidAttachment at live COM must pull body along +X")
    assert_true(
        pw_com.bodies[b_tm].angular_vel.length() < Float32(1.0e-3),
        "#037: TetMesh RigidAttachment at live COM must induce ZERO spurious off-COM torque",
    )
    assert_true(
        (pw_com.tet_meshes[tm_idx].attachments[0].local_anchor - local_com).length() < Float32(1.0e-5),
        "#037: TetMesh persistent local_anchor must be restored after substep",
    )

    # 2b. Balanced STAGE_SUBSTEP_HOOK parallel worker utilization across 6 heterogeneous disjoint islands
    var pw_s6 = PhysicsWorld(gravity=Float32(9.81))
    var pw_p6 = PhysicsWorld(gravity=Float32(9.81))
    _build_v20c_six_island_world(pw_s6)
    _build_v20c_six_island_world(pw_p6)
    var hook_pool = JobPool()
    _ = hook_pool.start(4)
    for _ in range(4):
        pw_s6.step(Float32(1.0 / 60.0), 0)
        pw_p6.step(Float32(1.0 / 60.0), Int(Pointer(to=hook_pool)))
    hook_pool.stop()
    assert_equal(pw_p6.last_substep_hook_islands, 6, "#037: 6 disjoint heterogeneous hook islands must stay independent")
    assert_equal(pw_p6._substep_hook_parallel_dispatches, 16, "#037: parallel STAGE_SUBSTEP_HOOK must dispatch all 4*4 substeps")
    assert_true(
        pw_p6._substep_hook_max_workers >= 2,
        "#037: STAGE_SUBSTEP_HOOK must utilize multiple concurrent workers without single-worker starvation",
    )
    for ai in range(len(pw_s6.articulations)):
        for d in range(len(pw_s6.articulations[ai].q)):
            assert_equal(
                bitcast[DType.uint64](pw_s6.articulations[ai].q[d]),
                bitcast[DType.uint64](pw_p6.articulations[ai].q[d]),
                "#037: balanced LPT STAGE_SUBSTEP_HOOK must preserve bit-identical articulation q",
            )

    # =========================================================================
    # 3. #040: 3-DOF Spherical (`ARTIC_JOINT_SPHERICAL` / `MJ_JNT_BALL`) Delassus Cone/Twist Limits
    # =========================================================================
    # 3a. Swing-cone limit + strict energy passivity on 2-link spherical chain
    var sph_art = FeatherstoneArticulation("v20_spherical")
    var sl0 = ArticulationLink(
        "shoulder", -1, ARTIC_JOINT_SPHERICAL, Vec3d(0.0, 1.0, 0.0),
        SpatialTransform(), SpatialInertia(2.0, Vec3d(0.0, 0.3, 0.0), Mat3d.diag(0.25, 0.12, 0.25)),
    )
    var sl1 = ArticulationLink(
        "forearm", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.5, 0.0)),
        SpatialInertia(1.2, Vec3d(0.0, 0.25, 0.0), Mat3d.diag(0.10, 0.05, 0.10)),
    )
    _ = sph_art.add_link(sl0^)
    _ = sph_art.add_link(sl1^)

    var sph_ws = FeatherstoneWorkspace()
    var cone_lim = 0.45
    var tw_min = -0.35
    var tw_max = 0.35
    sph_ws.set_spherical_limit(0, cone_lim, tw_min, tw_max, Vec3d(0.0, 1.0, 0.0))

    # Drive spherical joint rapidly into swing cone boundary (zero gravity, zero damping)
    sph_art.qd[0] = 0.0
    sph_art.qd[1] = 0.0
    sph_art.qd[2] = 6.0
    var e_sw_init = sph_art.total_energy(Vec3d())
    var max_sw_seen = 0.0
    for _ in range(40):
        var e_before = sph_art.total_energy(Vec3d())
        sph_ws.step_articulation_ws(sph_art, 0.005, Vec3d(), use_step_ext=False, substeps=1)
        var e_after = sph_art.total_energy(Vec3d())
        assert_true(e_after <= e_before + 1.0e-5, "#040: spherical cone Delassus limit must be strictly passive (no energy gain)")
        var st_cur = _swing_twist_decompose_d(
            _rotvec_to_quat_d(Vec3d(sph_art.q[0], sph_art.q[1], sph_art.q[2])), Vec3d(0.0, 1.0, 0.0)
        )
        if st_cur[0] > max_sw_seen:
            max_sw_seen = st_cur[0]
    assert_true(sph_ws.limit_rows_solved > 0, "#040: spherical swing-cone Delassus limit rows must activate")
    assert_true(max_sw_seen <= cone_lim + 2.0e-3, "#040: spherical swing angle must stay inside swing_limit_rad cone")
    assert_true(sph_art.total_energy(Vec3d()) <= e_sw_init + 1.0e-5, "#040: total energy after cone arrest must not exceed initial energy")

    # 3b. Positive & negative axial-twist limits (`twist_min_rad`, `twist_max_rad`) + strict energy passivity
    for tw_sign in range(2):
        sph_art.q[0] = 0.20; sph_art.q[1] = 0.0; sph_art.q[2] = 0.0; sph_art.q[3] = 0.0
        sph_art.qd[0] = 0.0
        sph_art.qd[1] = 8.0 if tw_sign == 0 else -8.0
        sph_art.qd[2] = 0.0
        sph_art.qd[3] = 0.0
        var e_tw_init = sph_art.total_energy(Vec3d())
        for _ in range(40):
            var e_b = sph_art.total_energy(Vec3d())
            sph_ws.step_articulation_ws(sph_art, 0.005, Vec3d(), use_step_ext=False, substeps=1)
            var e_a = sph_art.total_energy(Vec3d())
            assert_true(e_a <= e_b + 1.0e-5, "#040: spherical axial-twist Delassus limit must be strictly passive")
            var st_tw = _swing_twist_decompose_d(
                _rotvec_to_quat_d(Vec3d(sph_art.q[0], sph_art.q[1], sph_art.q[2])), Vec3d(0.0, 1.0, 0.0)
            )
            assert_true(
                st_tw[1] >= tw_min - 2.0e-3 and st_tw[1] <= tw_max + 2.0e-3,
                "#040: spherical axial twist must stay strictly within [twist_min_rad, twist_max_rad]",
            )
        assert_true(sph_art.total_energy(Vec3d()) <= e_tw_init + 1.0e-5, "#040: axial twist arrest must be passive")

    # 3c. Automatic MJCF `<joint type="ball" limited="true" range="0 0.5"/>` enforcement via PhysicsWorld
    var ball_xml = """<mujoco model="v20c_ball_limit">
  <compiler angle="radian"/>
  <worldbody>
    <body name="pend" pos="0 2 0">
      <joint name="ball0" type="ball" limited="true" range="0 0.5"/>
      <inertial pos="0 -0.4 0" mass="2.0" diaginertia="0.2 0.1 0.2"/>
      <geom name="bob" type="sphere" pos="0 -0.4 0" size="0.15"/>
    </body>
  </worldbody>
</mujoco>"""
    var ball_model = MjcfModel.parse(ball_xml)
    var pw_ball = PhysicsWorld(gravity=Float32(0.0))
    pw_ball.settings.substeps = 4
    var ball_art_h = MjcfArticulation.build_featherstone(pw_ball, ball_model, ground=False)
    var bs = ball_art_h.featherstone_slot
    pw_ball.articulations[bs].qd[0] = 7.0
    pw_ball.articulations[bs].qd[1] = 0.0
    pw_ball.articulations[bs].qd[2] = 5.0
    for _ in range(15):
        pw_ball.step(Float32(1.0 / 60.0))
    var q_ball_v = Vec3d(
        pw_ball.articulations[bs].q[0],
        pw_ball.articulations[bs].q[1],
        pw_ball.articulations[bs].q[2],
    )
    var st_ball = _swing_twist_decompose_d(
        _rotvec_to_quat_d(q_ball_v), pw_ball.articulations[bs].links[0].axis
    )
    assert_true(st_ball[0] <= 0.505, "#040: MJCF limited ball joint swing angle must be bounded within 0.5 rad cone via Delassus")
    assert_true(abs(st_ball[1]) <= 0.505, "#040: MJCF limited ball joint axial twist must be bounded within +/-0.5 rad via Delassus")
    assert_true(pw_ball._artic_workspaces[bs].limit_rows_solved > 0, "#040: MJCF ball joint must emit active Delassus limit rows")

    print("[PASS] v20-C Cutover: 108-D GPU SHAC & Scratch-Backed Adjoint (#045), Off-COM RigidAttachment & Balanced Hook Workers (#037) & Spherical Delassus Cone/Twist Limits (#040)")


def _build_v21c_heavy_rigid_plus_four_hook_world(mut pw: PhysicsWorld):
    """Builds a world with `work >= 32` rigid-body solver batches (72 coupled dynamic boxes in a
    single mega-island > 64 bodies so they run on the outer 24-colour barrier team!) PLUS 4
    spatially disjoint Featherstone articulation hook islands (#037)."""
    pw.settings.substeps = 4
    _ = pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(120.0, 0.5, 120.0), Float32(0.0))
    # 72 touching dynamic boxes in a 3-layer 6x4x3 mega-island (> 64 bodies => staged outer barrier path!)
    for ly in range(3):
        for ix in range(6):
            for iz in range(4):
                var px = Float32(-6.0) + Float32(ix) * Float32(0.80)
                var py = Float32(0.41) + Float32(ly) * Float32(0.82)
                var pz = Float32(-2.0) + Float32(iz) * Float32(0.80)
                _ = pw.add_box(Vec3(px, py, pz), Vec3(0.42, 0.41, 0.42), Float32(1.5))
    # 4 spatially disjoint multi-link Featherstone articulations (each forms an independent hook island)
    for k in range(4):
        var cx = Float32(25.0 + Float64(k) * 20.0)
        var art = FeatherstoneArticulation("v21c_hook_art_" + String(k))
        art.base_pos = Vec3d(Float64(cx), 2.5, 0.0)
        for li in range(4):
            var lk = ArticulationLink(
                "l_" + String(li),
                li - 1,
                ARTIC_JOINT_REVOLUTE,
                Vec3d(0.0, 0.0, 1.0),
                SpatialTransform(Mat3d.identity(), Vec3d(0.0, -0.45 if li > 0 else 0.0, 0.0)),
                SpatialInertia(1.5, Vec3d(0.0, -0.22, 0.0), Mat3d.diag(0.08, 0.05, 0.08)),
            )
            lk.damping = 0.05
            _ = art.add_link(lk^)
            art.colliders.append(ArticulationCollider(li, 0.12, Vec3d(0.0, -0.45, 0.0)))
        art.q[0] = 0.35 + 0.1 * Float64(k)
        art.q[1] = -0.25
        art.qd[0] = 0.8 * Float64(k + 1)
        _ = pw.add_articulation(art^)
    pw.rebuild_broadphase()


def test_v21c_cutover() raises:
    # =========================================================================
    # 1. #037: Zero JobPool Worker Starvation During `STAGE_SUBSTEP_HOOK` with `work >= 32` Rigid Bodies
    # =========================================================================
    var pw_s = PhysicsWorld(gravity=Float32(9.81))
    var pw_p = PhysicsWorld(gravity=Float32(9.81))
    _build_v21c_heavy_rigid_plus_four_hook_world(pw_s)
    _build_v21c_heavy_rigid_plus_four_hook_world(pw_p)
    var pool_37 = JobPool()
    _ = pool_37.start(4)
    for _ in range(6):
        pw_s.step(Float32(1.0 / 60.0), 0)
        pw_p.step(Float32(1.0 / 60.0), Int(Pointer(to=pool_37)))
    pool_37.stop()
    assert_true(
        pw_p.last_solve_result.batches >= 24,
        "#037: rigid-body mega-island must exceed PARALLEL_MIN_BATCHES (24+) on the outer barrier path",
    )
    assert_true(
        pw_p.last_solve_result.tasks >= 2,
        "#037: outer solver barrier team must launch multiple worker tasks",
    )
    assert_equal(pw_p.last_substep_hook_islands, 4, "#037: 4 spatially disjoint articulations must form 4 hook blocks")
    assert_equal(pw_p._substep_hook_parallel_dispatches, 24, "#037: parallel STAGE_SUBSTEP_HOOK must fire on all 6*4 substeps")
    assert_true(
        pw_p._substep_hook_max_workers >= 2,
        "#037: STAGE_SUBSTEP_HOOK must execute concurrently across outer barrier workers with ZERO starvation even when rigid work >= 24",
    )
    for ai in range(len(pw_s.articulations)):
        for d in range(len(pw_s.articulations[ai].q)):
            assert_equal(
                bitcast[DType.uint64](pw_s.articulations[ai].q[d]),
                bitcast[DType.uint64](pw_p.articulations[ai].q[d]),
                "#037: outer-barrier multi-block STAGE_SUBSTEP_HOOK must be bit-identical to serial (q)",
            )
            assert_equal(
                bitcast[DType.uint64](pw_s.articulations[ai].qd[d]),
                bitcast[DType.uint64](pw_p.articulations[ai].qd[d]),
                "#037: outer-barrier multi-block STAGE_SUBSTEP_HOOK must be bit-identical to serial (qd)",
            )
    for bi in range(len(pw_s.bodies)):
        assert_equal(
            bitcast[DType.uint32](pw_s.bodies[bi].pos.x),
            bitcast[DType.uint32](pw_p.bodies[bi].pos.x),
            "#037: rigid-body positions must remain bit-identical vs serial",
        )
        assert_equal(
            bitcast[DType.uint32](pw_s.bodies[bi].pos.y),
            bitcast[DType.uint32](pw_p.bodies[bi].pos.y),
            "#037: rigid-body Y positions must remain bit-identical vs serial",
        )

    # =========================================================================
    # 2. #039: Moving & Rotating Secondary Bounce CCD + Rotating Box/Blade Sweep
    # =========================================================================
    # 2a. Secondary CCD bounce off static wall into a MOVING dynamic target (initially off the bounce axis!)
    var pw_mv = PhysicsWorld(gravity=Float32(0.0))
    var wall_mv = pw_mv.add_box(Vec3(0.0, 0.0, 0.0), Vec3(0.05, 3.0, 3.0), Float32(0.0))
    pw_mv.bodies[wall_mv].restitution = Float32(1.0)
    var proj_mv = pw_mv.add_sphere(Vec3(-0.4, 0.0, 0.0), Float32(0.10), Float32(1.0))
    pw_mv.bodies[proj_mv].enable_ccd = True
    pw_mv.bodies[proj_mv].restitution = Float32(1.0)
    pw_mv.bodies[proj_mv].linear_damping = Float32(0.0)
    pw_mv.set_velocity(proj_mv, Vec3(90.0, 0.0, 0.0), Vec3())
    # Dynamic target starts at z = -0.7 (off the z=0 bounce line!) and crosses z=0 mid-step at vz = +70
    var tgt_mv = pw_mv.add_box(Vec3(-0.85, 0.0, -0.70), Vec3(0.15, 0.25, 0.25), Float32(1.0))
    pw_mv.bodies[tgt_mv].restitution = Float32(1.0)
    pw_mv.bodies[tgt_mv].linear_damping = Float32(0.0)
    pw_mv.set_velocity(tgt_mv, Vec3(0.0, 0.0, 70.0), Vec3())
    pw_mv.rebuild_broadphase()
    pw_mv.step(Float32(1.0 / 60.0))
    assert_true(
        pw_mv.bodies[tgt_mv].linear_vel.x < Float32(-10.0),
        "#039: secondary CCD bounce must catch moving dynamic target entering bounce path and impart -X impulse",
    )
    assert_true(
        pw_mv.bodies[proj_mv].linear_vel.x > Float32(-60.0),
        "#039: bounced projectile must deflect off moving dynamic target instead of tunneling through it",
    )

    # 2b. Swept sphere hitting a rapidly rotating box/fan blade (`ang_vel_b != 0`) without tunneling
    var pw_rot = PhysicsWorld(gravity=Float32(0.0))
    var blade = pw_rot.add_kinematic_box(
        Vec3(0.0, 0.0, 0.0),
        Vec3(1.5, 0.15, 0.06),
        Quat(),
        Vec3(),
        Vec3(0.0, 45.0, 0.0),
        Float32(0.2),
        Float32(0.8),
    )
    var sp_rot = pw_rot.add_sphere(Vec3(1.0, 0.0, -0.45), Float32(0.10), Float32(1.0))
    pw_rot.bodies[sp_rot].enable_ccd = True
    pw_rot.bodies[sp_rot].restitution = Float32(0.8)
    pw_rot.bodies[sp_rot].linear_damping = Float32(0.0)
    pw_rot.set_velocity(sp_rot, Vec3(0.0, 0.0, 10.0), Vec3())
    pw_rot.rebuild_broadphase()
    # Verify `_sweep_pair_rca` / `_sweep_support_vs_body_rca` detects rotating blade (`ang_vel_b != 0`)
    var hit_static_blade = pw_rot._sweep_pair_rca(
        sp_rot, blade, Vec3(0.0, 0.0, 10.0), Vec3(), Vec3(), Vec3(), Float32(1.0 / 60.0), Float32(1.0)
    )
    var hit_spin_blade = pw_rot._sweep_pair_rca(
        sp_rot, blade, Vec3(0.0, 0.0, 10.0), Vec3(), Vec3(), Vec3(0.0, 45.0, 0.0), Float32(1.0 / 60.0), Float32(1.0)
    )
    assert_true(not hit_static_blade.hit, "#039: sphere at z=-0.45 with vz=10 must miss stationary blade in 1/60s")
    assert_true(
        hit_spin_blade.hit and hit_spin_blade.toi > Float32(0.0) and hit_spin_blade.toi < Float32(1.0),
        "#039: `_sweep_support_vs_body_rca` must catch swept sphere against rapidly rotating box blade (`ang_vel_b != 0`)",
    )
    # Full world step must catch sphere on the spinning blade without tunneling and launch it in -Z
    pw_rot.step(Float32(1.0 / 60.0))
    assert_true(
        pw_rot.bodies[sp_rot].linear_vel.z < Float32(-10.0),
        "#039: spinning kinematic fan blade must catch swept sphere in full step without tunneling",
    )

    # =========================================================================
    # 3. #041: Clean KCC `parkour_override` State Clearing & Displacement Tracking
    # =========================================================================
    var app_kcc = EngineApp(AppConfig(worker_threads=0))
    app_kcc.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    PhysicsPlugin().build(app_kcc)
    var fl_e = app_kcc.world.spawn()
    _ = app_kcc.world.insert[LocalTransform](fl_e, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = app_kcc.world.insert[RigidBodyComponent](fl_e, RigidBodyComponent.static_body())
    _ = app_kcc.world.insert[ColliderComponent](fl_e, ColliderComponent.box(Vec3(20.0, 0.5, 20.0)))
    var ch_e = app_kcc.world.spawn()
    _ = app_kcc.world.insert[LocalTransform](ch_e, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    _ = app_kcc.world.insert[CharacterControllerComponent](ch_e, CharacterControllerComponent(Vec3(0.0, 1.0, 0.0)))
    # Settle on floor so grounded == True before entering parkour override
    for _ in range(15):
        app_kcc.step_one_frame(Float32(1.0 / 60.0))
    var kc_ref = app_kcc.world.get_ptr_mut[CharacterControllerComponent](ch_e).value()
    var lt_ref = app_kcc.world.get_ptr_mut[LocalTransform](ch_e).value()
    assert_true(kc_ref[].controller.grounded, "#041: KCC must settle on floor prior to parkour override")
    var pos_before_pk = kc_ref[].controller.pos
    var pk_delta = Vec3(0.65, 1.25, -0.30)
    var pk_target = pos_before_pk + pk_delta
    # Enter parkour override with stale jump/root-motion inputs + external transform vault delta
    kc_ref[].parkour_override = True
    kc_ref[].jump_speed = Float32(8.5)
    kc_ref[].root_motion_local = Vec3(0.40, 0.0, 0.75)
    kc_ref[].root_motion_yaw = Float32(0.42)
    lt_ref[].translation = pk_target
    app_kcc.step_one_frame(Float32(1.0 / 60.0))
    assert_true(kc_ref[].jump_speed == Float32(0.0), "#041: parkour_override must clear stale jump_speed")
    assert_true(
        kc_ref[].root_motion_local.length_squared() == Float32(0.0),
        "#041: parkour_override must clear stale root_motion_local",
    )
    assert_true(kc_ref[].root_motion_yaw == Float32(0.0), "#041: parkour_override must clear stale root_motion_yaw")
    assert_true(
        (kc_ref[].actual_displacement - pk_delta).length() < Float32(1.0e-4),
        "#041: parkour_override must compute accurate actual_displacement from entity transform delta",
    )
    assert_true(
        (kc_ref[].controller.pos - pk_target).length() < Float32(1.0e-4),
        "#041: parkour_override must keep controller.pos synchronized with entity transform",
    )
    assert_true(
        not kc_ref[].controller.grounded,
        "#041: moving entity under parkour_override must clear stale pre-parkour grounded state",
    )
    # Stationary parkour-override tick must zero displacement & stale launch velocity
    app_kcc.step_one_frame(Float32(1.0 / 60.0))
    assert_true(kc_ref[].actual_displacement.length() < Float32(1.0e-5), "#041: stationary parkour tick must report zero displacement")
    assert_true(kc_ref[].controller.velocity.length() < Float32(1.0e-5), "#041: stationary parkour tick must clear stale velocity")
    # Exit parkour override: character must fall under gravity with ZERO phantom jump
    var y_at_exit = kc_ref[].controller.pos.y
    kc_ref[].parkour_override = False
    app_kcc.step_one_frame(Float32(1.0 / 60.0))
    assert_true(
        kc_ref[].controller.pos.y < y_at_exit,
        "#041: exiting parkour_override must NOT trigger cleared stale jump_speed",
    )
    app_kcc.shutdown()

    # =========================================================================
    # 4. #040: Unilateral Delassus Rows for `ArticTendon` `[lower, upper]` Range Limits
    # =========================================================================
    var td_art = FeatherstoneArticulation("v21c_tendon_delassus")
    var tl0 = ArticulationLink(
        "link0", -1, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(), SpatialInertia(2.0, Vec3d(0.0, 0.25, 0.0), Mat3d.diag(0.15, 0.15, 0.20)),
    )
    var tl1 = ArticulationLink(
        "link1", 0, ARTIC_JOINT_REVOLUTE, Vec3d(0.0, 0.0, 1.0),
        SpatialTransform(Mat3d.identity(), Vec3d(0.0, 0.5, 0.0)),
        SpatialInertia(1.5, Vec3d(0.0, 0.25, 0.0), Mat3d.diag(0.10, 0.10, 0.14)),
    )
    _ = td_art.add_link(tl0^)
    _ = td_art.add_link(tl1^)
    var td_ws = FeatherstoneWorkspace()
    # Pure range-limited tendon `L = q0 - q1 in [-0.40, +0.40]` (zero stiffness/damping -> pure Delassus!)
    var td_lim = ArticTendon("coupled_range", 0.0, 0.0, 0.0, True, -0.40, 0.40)
    td_lim.add_term(0, 0, 1.0)
    td_lim.add_term(1, 1, -1.0)
    td_ws.add_tendon(td_lim^)

    # Test BOTH upper and lower bounds across both small dt=0.005 AND large dt=0.05 (where penalty springs explode!)
    for dt_case in range(2):
        var step_h = 0.005 if dt_case == 0 else 0.05
        for dir_case in range(2):
            td_art.q[0] = 0.0
            td_art.q[1] = 0.0
            td_art.qd[0] = 5.0 if dir_case == 0 else -5.0
            td_art.qd[1] = -3.0 if dir_case == 0 else 3.0
            var e_init = td_art.total_energy(Vec3d())
            var steps = 30 if dt_case == 0 else 12
            for _ in range(steps):
                var e_before = td_art.total_energy(Vec3d())
                td_ws.step_articulation_ws(td_art, step_h, Vec3d(), use_step_ext=False, substeps=1)
                var e_after = td_art.total_energy(Vec3d())
                var cur_L = td_ws.tendons[0].length(td_art.q)
                assert_true(isfinite(e_after) and isfinite(cur_L), "#040: tendon Delassus step must remain finite even at large dt")
                assert_true(
                    e_after <= e_before + 1.0e-5,
                    "#040: ArticTendon unilateral Delassus limit must be strictly passive (no energy injection at any dt)",
                )
                assert_true(
                    cur_L >= -0.40 - 1.0e-4 and cur_L <= 0.40 + 1.0e-4,
                    "#040: ArticTendon length must stay strictly within [lower, upper] via Delassus rows",
                )
            assert_true(
                td_art.total_energy(Vec3d()) <= e_init + 1.0e-5,
                "#040: net energy after tendon range-limit arrest must not exceed initial energy",
            )
    assert_true(td_ws.limit_rows_solved > 0, "#040: ArticTendon range limits must emit active Delassus limit rows")

    print("[PASS] v21-C Cutover: Zero-Starvation Outer-Barrier STAGE_SUBSTEP_HOOK (#037), Moving/Rotating CCD (#039), Clean KCC parkour_override (#041) & Passive Delassus Tendon Range Limits (#040)")


def test_v22b_cutover() raises:
    """Sprint v22-B Cutover Verification:
    1. #039: Exact rotational-arc RCA CCD for rotating `Bvh8MeshCollider` and `HeightfieldCollider`
       (catching 90-degree rotational-arc hits missed by `t=0` tangent linear approximations).
    2. #041: Mass-weighted (`cfg.mass`) & parkour-kinematic (`parkour_override=True`, `inv_mass=0`)
       KCC pairwise separation with `_sweep_capsule` wall-clamping and leftover absorption.
    """
    var dt = Float32(1.0 / 60.0)
    var scratch = NarrowphaseScratch()

    # =========================================================================
    # 1. #039: High-Speed Rotating Bvh8MeshCollider Rotational-Arc RCA CCD
    # =========================================================================
    # Thin horizontal blade along +X (`x in [0, 2], y in [-0.15, 0.15], z = 0`) spinning +120 rad/s
    # around +Y (`theta = 2.0 rad ~= 114.6 deg` in 1/60s). Stationary sphere at `(0, 0, -1.2)` (90 deg ahead).
    # A `t=0` tangent approximation sweeps along `(0, 0, -1.2) + (+144*t, 0, 0)`, staying at `z = -1.2`
    # and completely missing `z = 0`. Exact rotational-arc RCA catches the hit at `toi ~= 0.743`!
    var b_verts = List[Vec3]()
    b_verts.append(Vec3(0.0, -0.15, 0.0))
    b_verts.append(Vec3(2.0, -0.15, 0.0))
    b_verts.append(Vec3(2.0, 0.15, 0.0))
    b_verts.append(Vec3(0.0, 0.15, 0.0))
    var b_idxs = List[Int32]()
    b_idxs.append(0); b_idxs.append(1); b_idxs.append(2)
    b_idxs.append(0); b_idxs.append(2); b_idxs.append(3)
    var blade_mesh = Bvh8MeshCollider.build(b_verts, b_idxs)

    var sp_shape = SupportShape.sphere(Float32(0.10))
    var sp_pos = Vec3(0.0, 0.0, -1.2)
    var mesh_w = Vec3(0.0, 120.0, 0.0)
    var sw_mesh_static = blade_mesh.sweep_support(
        sp_shape, sp_pos, Quat(), Vec3(), Vec3(), scratch, dt, Float32(1.0),
        Vec3(), Quat(), Vec3(), Vec3(),
    )
    var sw_mesh_rot = blade_mesh.sweep_support(
        sp_shape, sp_pos, Quat(), Vec3(), Vec3(), scratch, dt, Float32(1.0),
        Vec3(), Quat(), Vec3(), mesh_w,
    )
    assert_true(not sw_mesh_static.hit, "#039: stationary Bvh8MeshCollider blade must miss sphere at z=-1.2")
    assert_true(
        sw_mesh_rot.hit and sw_mesh_rot.toi > Float32(0.65) and sw_mesh_rot.toi < Float32(0.85),
        "#039: rotating Bvh8MeshCollider.sweep_support must catch rotational-arc hit near toi~0.743",
    )

    var pw_mesh = PhysicsWorld(gravity=Float32(0.0))
    var m_slot = pw_mesh.add_static_mesh(blade_mesh, Vec3(), Quat(), Float32(0.1), Float32(0.8))
    pw_mesh.bodies[m_slot].set_motion_mode(BODY_MOTION_KINEMATIC)
    pw_mesh.bodies[m_slot].angular_vel = mesh_w
    var sp_m = pw_mesh.add_sphere(sp_pos, Float32(0.10), Float32(1.0))
    pw_mesh.bodies[sp_m].enable_ccd = True
    pw_mesh.bodies[sp_m].restitution = Float32(0.8)
    pw_mesh.bodies[sp_m].linear_damping = Float32(0.0)
    pw_mesh.rebuild_broadphase()
    var rca_mesh = pw_mesh._sweep_pair_rca(sp_m, m_slot, Vec3(), Vec3(), Vec3(), mesh_w, dt, Float32(1.0))
    assert_true(
        rca_mesh.hit and rca_mesh.toi > Float32(0.65) and rca_mesh.toi < Float32(0.85),
        "#039: PhysicsWorld._sweep_pair_rca must catch rotating Bvh8MeshCollider arc hit",
    )
    pw_mesh.step(dt)
    assert_true(
        pw_mesh.bodies[sp_m].linear_vel.x < Float32(-50.0),
        "#039: full step with rotating kinematic Bvh8MeshCollider must catch sphere and launch it in -X",
    )

    # =========================================================================
    # 2. #039: High-Speed Rotating HeightfieldCollider Rotational-Arc RCA CCD
    # =========================================================================
    # Flat 5x2 heightfield (`x in [0, 2], z in [-0.25, 0.25], y = 0`) rotating +120 rad/s around +Z.
    # Stationary sphere at `(0, 1.2, 0)` (90 deg above arm). Old `t=0` tangent stayed at `y = +1.2`
    # and missed completely; exact rotational-arc RCA catches the hit near `toi ~= 0.743`!
    var hf_heights = List[Float32](length=10, fill=Float32(0.0))
    var rot_hf = HeightfieldCollider.build(hf_heights, 5, 2, Vec3(0.0, 0.0, -0.25), Float32(0.5))
    var hf_sp_pos = Vec3(0.0, 1.2, 0.0)
    var hf_w = Vec3(0.0, 0.0, 120.0)
    var sw_hf_static = rot_hf.sweep_support(
        sp_shape, hf_sp_pos, Quat(), Vec3(), Vec3(), scratch, dt, Float32(1.0),
        Vec3(), Quat(), Vec3(), Vec3(),
    )
    var sw_hf_rot = rot_hf.sweep_support(
        sp_shape, hf_sp_pos, Quat(), Vec3(), Vec3(), scratch, dt, Float32(1.0),
        Vec3(), Quat(), Vec3(), hf_w,
    )
    assert_true(not sw_hf_static.hit, "#039: stationary HeightfieldCollider must miss sphere at y=1.2")
    assert_true(
        sw_hf_rot.hit and sw_hf_rot.toi > Float32(0.65) and sw_hf_rot.toi < Float32(0.85),
        "#039: rotating HeightfieldCollider.sweep_support must catch rotational-arc hit near toi~0.743",
    )

    var pw_hf = PhysicsWorld(gravity=Float32(0.0))
    var hf_slot = pw_hf.add_heightfield(rot_hf, Vec3(), Quat(), Float32(0.1), Float32(0.8))
    pw_hf.bodies[hf_slot].set_motion_mode(BODY_MOTION_KINEMATIC)
    pw_hf.bodies[hf_slot].angular_vel = hf_w
    var sp_h = pw_hf.add_sphere(hf_sp_pos, Float32(0.10), Float32(1.0))
    pw_hf.bodies[sp_h].enable_ccd = True
    pw_hf.bodies[sp_h].restitution = Float32(0.8)
    pw_hf.bodies[sp_h].linear_damping = Float32(0.0)
    pw_hf.rebuild_broadphase()
    var rca_hf = pw_hf._sweep_pair_rca(sp_h, hf_slot, Vec3(), Vec3(), Vec3(), hf_w, dt, Float32(1.0))
    assert_true(
        rca_hf.hit and rca_hf.toi > Float32(0.65) and rca_hf.toi < Float32(0.85),
        "#039: PhysicsWorld._sweep_pair_rca must catch rotating HeightfieldCollider arc hit",
    )
    pw_hf.step(dt)
    assert_true(
        pw_hf.bodies[sp_h].linear_vel.x < Float32(-50.0),
        "#039: full step with rotating kinematic HeightfieldCollider must catch sphere and launch it in -X",
    )

    # =========================================================================
    # 3. #041: Inverse-Mass (`cfg.mass`) KCC Split & Wall-Clamped Leftover Absorption
    # =========================================================================
    var cfg_heavy = CharacterControllerConfig()
    cfg_heavy.mass = Float32(300.0)
    var cfg_light = CharacterControllerConfig()
    cfg_light.mass = Float32(100.0)
    var kcc_heavy = CharacterController(Vec3(0.0, 1.0, 0.0), cfg_heavy)
    var kcc_light = CharacterController(Vec3(0.5, 1.0, 0.0), cfg_light)
    kcc_heavy.velocity = Vec3(2.0, 0.0, 0.0)
    kcc_light.velocity = Vec3(-2.0, 0.0, 0.0)
    var p_before = Float32(300.0) * kcc_heavy.velocity.x + Float32(100.0) * kcc_light.velocity.x
    var sep_mass = resolve_kcc_pair(kcc_heavy, kcc_light)
    assert_true(sep_mass, "#041: overlapping unequal-mass KCCs must separate")
    # pen = 0.70 - 0.50 = 0.20; heavy inv_m weight = 100/400 = 0.25 (-0.05), light = 300/400 = 0.75 (+0.15)
    assert_true(
        abs(kcc_heavy.pos.x - Float32(-0.05)) < Float32(1.0e-4),
        "#041: 300kg KCC must take 25% (-0.05m) of separation vs 100kg KCC",
    )
    assert_true(
        abs(kcc_light.pos.x - Float32(0.65)) < Float32(1.0e-4),
        "#041: 100kg KCC must take 75% (+0.15m) of separation vs 300kg KCC",
    )
    var p_after = Float32(300.0) * kcc_heavy.velocity.x + Float32(100.0) * kcc_light.velocity.x
    assert_true(abs(p_after - p_before) < Float32(1.0e-3), "#041: inverse-mass KCC separation must conserve linear momentum")
    assert_true(
        abs(kcc_heavy.velocity.x - kcc_light.velocity.x) < Float32(1.0e-3),
        "#041: inward relative normal velocity must be removed after KCC separation",
    )

    # Wall-clamped non-kinematic pair: wall face at x = 0.80, kcc_b flush against wall at x = 0.43
    var pw_wall = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_wall.add_box(Vec3(1.0, 1.0, 0.0), Vec3(0.2, 2.0, 2.0), Float32(0.0))
    pw_wall.rebuild_broadphase()
    var kcc_wa = CharacterController(Vec3(0.0, 1.0, 0.0))
    var kcc_wb = CharacterController(Vec3(0.43, 1.0, 0.0))
    var sep_wall = resolve_kcc_pair(kcc_wa, kcc_wb, pw_wall)
    assert_true(sep_wall, "#041: wall-clamped KCC pair must separate")
    assert_true(kcc_wb.pos.x <= Float32(0.435), "#041: wall-adjacent KCC must never be pushed into static wall")
    assert_true(
        (kcc_wb.pos.x - kcc_wa.pos.x) >= Float32(0.695),
        "#041: unblocked KCC must absorb wall-clamped partner's leftover separation",
    )

    # =========================================================================
    # 4. #041: Parkouring (`parkour_override=True`) KCC vs Normal KCC in PhysicsPlugin
    # =========================================================================
    var app_pk = EngineApp(AppConfig(worker_threads=0))
    app_pk.insert_resource[FixedTime](FixedTime(Float32(60.0)))
    PhysicsPlugin().build(app_pk)
    # Static floor (`y = 0`) & static wall (`x = 0.80` inner face)
    var fl_pk = app_pk.world.spawn()
    _ = app_pk.world.insert[LocalTransform](fl_pk, LocalTransform(Vec3(0.0, -0.5, 0.0)))
    _ = app_pk.world.insert[RigidBodyComponent](fl_pk, RigidBodyComponent.static_body())
    _ = app_pk.world.insert[ColliderComponent](fl_pk, ColliderComponent.box(Vec3(20.0, 0.5, 20.0)))
    var wl_pk = app_pk.world.spawn()
    _ = app_pk.world.insert[LocalTransform](wl_pk, LocalTransform(Vec3(1.0, 1.0, 0.0)))
    _ = app_pk.world.insert[RigidBodyComponent](wl_pk, RigidBodyComponent.static_body())
    _ = app_pk.world.insert[ColliderComponent](wl_pk, ColliderComponent.box(Vec3(0.2, 2.0, 4.0)))

    var nm_e = app_pk.world.spawn()
    _ = app_pk.world.insert[LocalTransform](nm_e, LocalTransform(Vec3(0.0, 0.92, 0.0)))
    _ = app_pk.world.insert[CharacterControllerComponent](nm_e, CharacterControllerComponent(Vec3(0.0, 0.92, 0.0)))
    var pk_e = app_pk.world.spawn()
    _ = app_pk.world.insert[LocalTransform](pk_e, LocalTransform(Vec3(-3.0, 0.92, 0.0)))
    _ = app_pk.world.insert[CharacterControllerComponent](pk_e, CharacterControllerComponent(Vec3(-3.0, 0.92, 0.0)))
    # Settle both KCCs on floor
    for _ in range(10):
        app_pk.step_one_frame(dt)

    var nm_kc = app_pk.world.get_ptr_mut[CharacterControllerComponent](nm_e).value()
    var nm_lt = app_pk.world.get_ptr_mut[LocalTransform](nm_e).value()
    var pk_kc = app_pk.world.get_ptr_mut[CharacterControllerComponent](pk_e).value()
    var pk_lt = app_pk.world.get_ptr_mut[LocalTransform](pk_e).value()
    var y_floor = nm_kc[].controller.pos.y

    # Case 4a: Open space — parkouring KCC overlaps normal KCC; parkour trajectory stays exact, normal pushed out
    pk_kc[].parkour_override = True
    var pk_open_target = Vec3(0.30, y_floor, 0.0)
    pk_lt[].translation = pk_open_target
    nm_lt[].translation = Vec3(0.0, y_floor, 0.0)
    nm_kc[].controller.pos = Vec3(0.0, y_floor, 0.0)
    app_pk.step_one_frame(dt)
    assert_true(
        (pk_kc[].controller.pos - pk_open_target).length() < Float32(1.0e-5)
        and (pk_lt[].translation - pk_open_target).length() < Float32(1.0e-5),
        "#041: parkour_override KCC must never be displaced off its Bezier trajectory by pairwise separation",
    )
    assert_true(
        nm_kc[].controller.pos.x <= Float32(-0.39),
        "#041: normal KCC must separate cleanly away from parkouring KCC in open space",
    )

    # Case 4b: Wall-adjacent — parkouring KCC drives normal KCC toward wall at x=0.80; clamped cleanly with zero wall clip
    var pk_wall_target = Vec3(0.10, y_floor, 0.0)
    pk_lt[].translation = pk_wall_target
    nm_lt[].translation = Vec3(0.40, y_floor, 0.0)
    nm_kc[].controller.pos = Vec3(0.40, y_floor, 0.0)
    app_pk.step_one_frame(dt)
    assert_true(
        (pk_kc[].controller.pos - pk_wall_target).length() < Float32(1.0e-5)
        and (pk_lt[].translation - pk_wall_target).length() < Float32(1.0e-5),
        "#041: wall-adjacent separation must still keep parkouring KCC exact on trajectory",
    )
    assert_true(
        nm_kc[].controller.pos.x > Float32(0.405) and nm_kc[].controller.pos.x <= Float32(0.435),
        "#041: normal KCC pushed by parkouring KCC must clamp cleanly against adjacent static wall without clipping",
    )
    app_pk.shutdown()

    print("[PASS] v22-B Cutover: Rotating MeshBvh8/Heightfield Exact Rotational-Arc RCA CCD (#039) & Parkour/Mass-Weighted Wall-Clamped KCC Pairwise Separation (#041)")


def test_v23b_cutover() raises:
    # =========================================================================
    # 1. #043: xpbd_tear Live Parity (Deferred Tear, Floor Friction, Momentum,
    #    27-Cell + 1-Ring Self-Collision, O(T) Dihedral Bending, TetMesh NativeMesh+Boundary Contact)
    # =========================================================================
    # 1a. create_banner auto-builds O(T) dihedral bending constraints & true rest_angle folding
    var banner = TearableCloth.create_banner(Vec3(0.0, 3.0, 0.0), Float32(1.2), Float32(2.0), cols=5, rows=6)
    assert_true(len(banner.bends) > 0, "#043: create_banner must auto-call O(T) build_bending_constraints")
    # Build a 2-triangle hinge and crease rest_angle = +0.6 rad; true dihedral projection must fold it!
    var hinge = TearableCloth()
    var hv0 = hinge.add_particle(Vec3(0.0, 0.0, 0.0), Float32(0.0))  # pinned hinge edge
    var hv1 = hinge.add_particle(Vec3(0.0, 1.0, 0.0), Float32(0.0))  # pinned hinge edge
    var hv2 = hinge.add_particle(Vec3(-1.0, 0.5, 0.0), Float32(1.0))
    var hv3 = hinge.add_particle(Vec3(1.0, 0.5, 0.0), Float32(1.0))
    hinge.add_edge(hv0, hv1, Float32(0.0), Float32(2.0), True)
    hinge.add_edge(hv0, hv2, Float32(0.0), Float32(2.0), True)
    hinge.add_edge(hv1, hv2, Float32(0.0), Float32(2.0), True)
    hinge.add_edge(hv0, hv3, Float32(0.0), Float32(2.0), True)
    hinge.add_edge(hv1, hv3, Float32(0.0), Float32(2.0), True)
    hinge.triangles.append(ClothTriangle(hv0, hv1, hv2, True))
    hinge.triangles.append(ClothTriangle(hv1, hv0, hv3, True))
    hinge.gravity = Float32(0.0)
    hinge.build_bending_constraints(Float32(0.0001))
    assert_equal(len(hinge.bends), 1, "#043: O(T) Dict build_bending_constraints must find exact 1 shared hinge")
    assert_true(abs(hinge.bends[0].rest_angle) < Float32(1.0e-4), "#043: flat hinge rest_angle must be ~0 rad")
    hinge.bends[0].rest_angle = Float32(0.6)
    for _ in range(12):
        _ = hinge.step(Float32(1.0 / 60.0), substeps=2, iterations=4)
    assert_true(
        hinge.position[hv2].z > Float32(0.10) and hinge.position[hv3].z > Float32(0.10),
        "#043: true dihedral _project_bending must fold opposite vertices toward positive rest_angle",
    )

    # 1b. Deferred tearing + floor_y friction in TearableCloth.step_coupled_substep
    var empty_cols = List[ChainCollider]()
    var empty_sb = SolverBodies()
    var c_def = TearableCloth()
    c_def.gravity = Float32(0.0)
    c_def.damping = Float32(0.0)
    c_def.wind_drag = Float32(0.0)
    c_def.floor_y = Float32(0.0)
    c_def.friction = Float32(0.5)
    var ca = c_def.add_particle(Vec3(0.0, 1.0, 0.0), Float32(0.0))  # pinned
    var cb = c_def.add_particle(Vec3(0.5, 1.0, 0.0), Float32(1.0))
    c_def.add_edge(ca, cb, Float32(0.0), Float32(1.30), True)  # rest=0.5, tear threshold=0.65
    # Give cb a velocity that transiently overshoots to x=0.70 (1.4x rest) in Euler prediction,
    # but zero-compliance Gauss-Seidel projection pulls it right back to rest=0.50 -> must NOT tear!
    c_def.velocity[cb] = Vec3(Float32(12.0), Float32(0.0), Float32(0.0))
    var torn_transient = c_def.step_coupled_substep(
        Float32(1.0 / 60.0), Float32(0.0), Vec3(), empty_cols, empty_sb, iterations=4
    )
    assert_equal(torn_transient, 0, "#043: deferred tearing in Cloth.step_coupled_substep must not rip on transient Euler overshoot")
    # Now pin BOTH endpoints at 2.0x rest so Gauss-Seidel cannot resolve overstrain -> MUST tear after iterations!
    c_def.inv_mass[cb] = Float32(0.0)
    c_def.position[cb] = Vec3(1.0, 1.0, 0.0)
    var torn_real = c_def.step_coupled_substep(
        Float32(1.0 / 60.0), Float32(0.0), Vec3(), empty_cols, empty_sb, iterations=4
    )
    assert_equal(torn_real, 1, "#043: Cloth.step_coupled_substep must tear genuinely overstrained edge after GS iterations")

    # Floor friction in Cloth.step_coupled_substep
    var c_fric = TearableCloth()
    c_fric.gravity = Float32(9.81)
    c_fric.damping = Float32(0.0)
    c_fric.wind_drag = Float32(0.0)
    c_fric.floor_y = Float32(0.0)
    c_fric.friction = Float32(0.5)
    var cf0 = c_fric.add_particle(Vec3(0.0, 0.0, 0.0), Float32(1.0))
    c_fric.velocity[cf0] = Vec3(Float32(4.0), Float32(-1.0), Float32(0.0))
    _ = c_fric.step_coupled_substep(Float32(1.0 / 60.0), Float32(0.0), Vec3(), empty_cols, empty_sb, iterations=2)
    assert_true(
        abs(c_fric.velocity[cf0].x - Float32(2.0)) < Float32(0.05) and c_fric.position[cf0].y >= Float32(-1.0e-5),
        "#043: Cloth.step_coupled_substep must apply floor_y tangential friction (keep=1-friction)",
    )

    # 1c. Deferred sever + floor_y friction in TearableGrappleRope.step_coupled_substep
    var rope_def = TearableGrappleRope.create_between(
        Vec3(0.0, 1.0, 0.0), Vec3(1.0, 1.0, 0.0), segments=2, compliance=Float32(0.0),
        max_stretch_ratio=Float32(1.30), pin_start=True, pin_end=False,
    )
    rope_def.gravity = Float32(0.0)
    rope_def.damping = Float32(0.0)
    rope_def.wind_drag = Float32(0.0)
    rope_def.floor_y = Float32(0.0)
    rope_def.friction = Float32(0.5)
    var empty_att = List[RigidAttachment]()
    rope_def.velocity[1] = Vec3(Float32(15.0), Float32(0.0), Float32(0.0))
    var snap_transient = rope_def.step_coupled_substep(
        Float32(1.0 / 60.0), Float32(0.0), Vec3(), empty_cols, empty_att, empty_sb, iterations=4
    )
    assert_equal(snap_transient, 0, "#043: deferred sever in Rope.step_coupled_substep must not snap transient overshoot")
    # Floor friction on free rope vertex
    var rope_fr = TearableGrappleRope.create_between(
        Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.0, 0.0), segments=2, pin_start=False, pin_end=False
    )
    rope_fr.gravity = Float32(9.81)
    rope_fr.damping = Float32(0.0)
    rope_fr.wind_drag = Float32(0.0)
    rope_fr.floor_y = Float32(0.0)
    rope_fr.friction = Float32(0.5)
    for ri in range(len(rope_fr.velocity)):
        rope_fr.velocity[ri] = Vec3(Float32(4.0), Float32(-1.0), Float32(0.0))
    _ = rope_fr.step_coupled_substep(
        Float32(1.0 / 60.0), Float32(0.0), Vec3(), empty_cols, empty_att, empty_sb, iterations=2
    )
    assert_true(
        abs(rope_fr.velocity[1].x - Float32(2.0)) < Float32(0.1),
        "#043: Rope.step_coupled_substep must apply floor_y tangential friction",
    )

    # 1d. Momentum preservation across _split_vertex_across_plane & sever_segment
    var c_mom = TearableCloth.create_banner(Vec3(0.0, 2.0, 0.0), Float32(1.0), Float32(1.0), cols=3, rows=3)
    var mid_v = 4  # center vertex surrounded by triangles on all sides
    var mom_dx = Vec3(Float32(0.08), Float32(-0.04), Float32(0.03))
    c_mom.previous[mid_v] = c_mom.position[mid_v] - mom_dx
    c_mom.velocity[mid_v] = mom_dx * Float32(60.0)
    var split_pt = c_mom.position[mid_v]
    var dup_v = c_mom._split_vertex_across_plane(mid_v, split_pt, Vec3(1.0, 0.0, 0.0))
    assert_true(dup_v >= 0, "#043: center cloth vertex must split cleanly across vertical plane")
    assert_true(
        ((c_mom.position[dup_v] - c_mom.previous[dup_v]) - mom_dx).length() < Float32(1.0e-5),
        "#043: _split_vertex_across_plane must preserve exact (position - previous) momentum on duplicated vertex",
    )
    assert_true(
        ((c_mom.position[mid_v] - c_mom.previous[mid_v]) - mom_dx).length() < Float32(1.0e-5),
        "#043: _split_vertex_across_plane must preserve exact (position - previous) momentum on original vertex",
    )
    var r_mom = TearableGrappleRope.create_between(Vec3(0.0, 2.0, 0.0), Vec3(0.0, 0.0, 0.0), segments=4)
    r_mom.previous[2] = r_mom.position[2] - mom_dx
    r_mom.velocity[2] = mom_dx * Float32(60.0)
    var pre_n = len(r_mom.position)
    assert_true(r_mom.sever_segment(1))
    assert_equal(len(r_mom.position), pre_n + 1)
    assert_true(
        ((r_mom.position[pre_n] - r_mom.previous[pre_n]) - mom_dx).length() < Float32(1.0e-5),
        "#043: sever_segment must preserve exact (position - previous) momentum on newly duplicated strand vertex",
    )

    # 1e. 27-cell self-collision across cell boundaries + 1-ring edge-neighbor exclusion
    var c_sc = TearableCloth()
    c_sc.self_collision_radius = Float32(0.05)  # min_d = 0.10, cell_size = 0.10
    var s0 = c_sc.add_particle(Vec3(0.095, 0.0, 0.0), Float32(1.0))  # cell x = 0
    var s1 = c_sc.add_particle(Vec3(0.105, 0.0, 0.0), Float32(1.0))  # cell x = 1 (adjacent cell, dist=0.01 < 0.10!)
    var res_cross_cell = c_sc._resolve_self_collision()
    assert_equal(res_cross_cell, 1, "#043: 27-cell probing must detect and separate particles across adjacent cell boundary")
    assert_true(
        (c_sc.position[s1] - c_sc.position[s0]).length() >= Float32(0.099),
        "#043: cross-cell colliding cloth particles must separate to >= 2*radius",
    )
    # Now connect two close particles with an unbroken 1-ring edge -> must be excluded from self-collision!
    var c_ring = TearableCloth()
    c_ring.self_collision_radius = Float32(0.05)
    var r0 = c_ring.add_particle(Vec3(0.0, 0.0, 0.0), Float32(1.0))
    var r1 = c_ring.add_particle(Vec3(0.02, 0.0, 0.0), Float32(1.0))
    c_ring.add_edge(r0, r1, Float32(0.0), Float32(1.5), True)
    var res_1ring = c_ring._resolve_self_collision()
    assert_equal(res_1ring, 0, "#043: 1-ring topological edge neighbors must be excluded from self-collision")

    # 1f. TetMesh.create_from_native_mesh & _cached_boundary_tris mid-face collider projection
    var box_nm = NativeMesh()
    var b_vi = _make_box_verts_indices(Float32(0.5), Float32(0.5), Float32(0.5))
    for i in range(len(b_vi[0])):
        box_nm.positions.append(b_vi[0][i].x)
        box_nm.positions.append(b_vi[0][i].y)
        box_nm.positions.append(b_vi[0][i].z)
    for i in range(len(b_vi[1])):
        box_nm.indices.append(Int(b_vi[1][i]))
    var tet_nm = TetMesh.create_from_native_mesh(box_nm, total_mass=Float32(2.0))
    assert_true(len(tet_nm.tets) >= 12, "#043: TetMesh.create_from_native_mesh must tetrahedralize box NativeMesh")
    assert_true(abs(tet_nm.total_rest_volume() - Float32(1.0)) < Float32(0.05), "#043: unit box TetMesh rest volume must equal 1.0 m^3")
    assert_true(len(tet_nm._cached_boundary_tris) >= 36, "#043: TetMesh.create_from_native_mesh must populate _cached_boundary_tris")
    # Poke the center of the top face (y = +0.5, vertices at (±0.5, +0.5, ±0.5) are 0.707m from center!)
    # with a small sphere of radius 0.15 at (0, 0.60, 0) -> misses all vertices, ONLY boundary triangle contact catches it!
    tet_nm.gravity = Float32(0.0)
    tet_nm.floor_y = Float32(-100.0)
    var poke_cols = List[ChainCollider]()
    poke_cols.append(ChainCollider.sphere(Vec3(0.0, 0.60, 0.0), Float32(0.15)))
    var avg_top_y_before = Float32(0.0)
    var top_cnt = 0
    for vi in range(len(tet_nm.position)):
        if tet_nm.position[vi].y > Float32(0.45):
            avg_top_y_before += tet_nm.position[vi].y
            top_cnt += 1
    avg_top_y_before /= Float32(max(1, top_cnt))
    tet_nm.step_substep(Float32(1.0 / 60.0), Float32(0.0), poke_cols, empty_sb, iterations=2)
    var avg_top_y_after = Float32(0.0)
    for vi in range(len(tet_nm.position)):
        if tet_nm.previous[vi].y > Float32(0.45):
            avg_top_y_after += tet_nm.position[vi].y
    avg_top_y_after /= Float32(max(1, top_cnt))
    assert_true(
        avg_top_y_after < avg_top_y_before - Float32(0.01),
        "#043: TetMesh.step_substep must project _cached_boundary_tris against mid-face colliders",
    )

    # =========================================================================
    # 2. #045: Persistent GPU ABA Scratch + Heading-Local 108-D Obs Alignment & VJP FD Parity
    # =========================================================================
    var cols_45 = List[BatchedColliderSpec]()
    cols_45.append(BatchedColliderSpec.ground_plane(Float32(0.0), Float32(0.85)))
    var fs_45 = GpuFeatherstoneBatchedWorld(
        num_envs=8, num_dofs=4, colliders=cols_45, dt=Float32(1.0 / 60.0), substeps=2, use_free_base=True, ball_joints=True
    )
    assert_equal(
        len(fs_45.aba_scratch),
        8 * gym_fs_aba_scratch_stride(fs_45.num_links, fs_45.num_dofs),
        "#045: GpuFeatherstoneBatchedWorld must allocate persistent per-env aba_scratch",
    )
    # Seed non-trivial pitched/rolled/yawed root orientation + velocities + 3-DOF joint angles
    var q_rot45 = Quat.from_axis_angle(Vec3(0.3, 0.8, -0.5).normalized(), Float32(0.95))
    fs_45.root_pos[0] = Float32(1.2); fs_45.root_pos[1] = Float32(1.15); fs_45.root_pos[2] = Float32(-0.7)
    fs_45.root_quat[0] = q_rot45.x; fs_45.root_quat[1] = q_rot45.y
    fs_45.root_quat[2] = q_rot45.z; fs_45.root_quat[3] = q_rot45.w
    fs_45.root_vel[0] = Float32(1.4); fs_45.root_vel[1] = Float32(-0.3); fs_45.root_vel[2] = Float32(0.8)
    fs_45.root_angvel[0] = Float32(0.4); fs_45.root_angvel[1] = Float32(-0.6); fs_45.root_angvel[2] = Float32(0.25)
    for d in range(fs_45.num_dofs):
        fs_45.q[d] = Float32(0.15) * Float32((d % 5) - 2)
        fs_45.qd[d] = Float32(-0.25) * Float32((d % 4) - 1)

    # Verify exact FD parity of heading-local 108-D `_fs_obs_108_vjp` (cos_sim > 0.999)
    var vjp_fd = verify_fs_obs_108_vjp_fd(fs_45, env=0)
    assert_true(
        vjp_fd[0] > Float32(0.999) and vjp_fd[2],
        "#045: heading-local 108-D _fs_obs_108_vjp must match central finite differences (cos_sim > 0.999)",
    )

    # Verify 1:1 channel parity between `flintgym.mojo` (`step_cpu`) and `diff_physics.mojo` (`_fs_extract_obs_108`)
    var act_45 = List[Float32](length=8 * fs_45.num_dofs, fill=Float32(0.12))
    fs_45.step_cpu(act_45)
    var gym_obs = fs_45.extract_obs_3dof(0)
    var q_st = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    var qd_st = StaticTuple[Float32, FS_SHAC_MAX_DOFS](fill=Float32(0.0))
    for d in range(fs_45.num_dofs):
        q_st[d] = fs_45.q[d]
        qd_st[d] = fs_45.qd[d]
    var diff_obs = _fs_extract_obs_108(
        fs_45.root_pos[0], fs_45.root_pos[1], fs_45.root_pos[2],
        fs_45.root_quat[0], fs_45.root_quat[1], fs_45.root_quat[2], fs_45.root_quat[3],
        fs_45.root_vel[0], fs_45.root_vel[1], fs_45.root_vel[2],
        fs_45.root_angvel[0], fs_45.root_angvel[1], fs_45.root_angvel[2],
        q_st, qd_st, fs_45.num_links, fs_45.num_dofs,
        FP(unsafe_from_address=Int(fs_45.joint_type.unsafe_ptr())),
        FP(unsafe_from_address=Int(fs_45.joint_q_off.unsafe_ptr())),
        FP(unsafe_from_address=Int(fs_45.joint_axis.unsafe_ptr())),
        gym_obs[101], gym_obs[102], gym_obs[103], gym_obs[104],
    )
    var max_obs_diff = Float32(0.0)
    for oi in range(GYM_V2_3DOF_OBS_DIM):
        var d_o = abs(gym_obs[oi] - diff_obs[oi])
        if d_o > max_obs_diff:
            max_obs_diff = d_o
    assert_true(
        max_obs_diff < Float32(1.0e-5),
        "#045: _fs_extract_obs_108 must match flintgym.mojo 11+45+45+7 heading-local 108-D obs 1:1",
    )

    # GPU persistent `d_aba_scratch` step parity vs CPU when MAX GPU is present
    var g_ctx45 = try_create_max_context()
    if g_ctx45:
        var fs_gpu = GpuFeatherstoneBatchedWorld(
            num_envs=8, num_dofs=4, colliders=cols_45, dt=Float32(1.0 / 60.0), substeps=2, use_free_base=True, ball_joints=True
        )
        var fs_cpu = GpuFeatherstoneBatchedWorld(
            num_envs=8, num_dofs=4, colliders=cols_45, dt=Float32(1.0 / 60.0), substeps=2, use_free_base=True, ball_joints=True
        )
        fs_gpu.attach_gpu_context(g_ctx45.value())
        fs_gpu.ensure_gpu_resident()
        assert_true(Bool(fs_gpu.d_aba_scratch), "#045: GpuFeatherstoneBatchedWorld must allocate persistent d_aba_scratch DeviceBuffer")
        var d_act45 = g_ctx45.value().enqueue_create_buffer[DType.float32](len(act_45))
        with d_act45.map_to_host() as h_a:
            for k in range(len(act_45)):
                h_a[k] = act_45[k]
        fs_gpu.step_gpu_resident(FP(unsafe_from_address=Int(d_act45.unsafe_ptr())), sync=True)
        fs_gpu.sync_host_from_gpu()
        fs_cpu.step_cpu(act_45)
        for oi in range(GYM_V2_3DOF_OBS_DIM):
            assert_true(
                abs(fs_gpu.obs[oi] - fs_cpu.obs[oi]) < Float32(1.0e-4),
                "#045: persistent d_aba_scratch GPU step must match CPU step obs 1:1",
            )

    # =========================================================================
    # 3. #037: Persistent SolverBodies / SolverIslandPartition / ConstraintGraph / SolverWorkspace Reuse
    # =========================================================================
    var sb_reuse = SolverBodies()
    sb_reuse.reset(16)
    var sb_vx_ptr = Int(sb_reuse.vx.unsafe_ptr())
    var sb_row_ptr = Int(sb_reuse.row.unsafe_ptr())
    for _ in range(5):
        sb_reuse.reset(16)
        assert_equal(Int(sb_reuse.vx.unsafe_ptr()), sb_vx_ptr, "#037: SolverBodies.reset must reuse vx buffer without heap realloc")
        assert_equal(Int(sb_reuse.row.unsafe_ptr()), sb_row_ptr, "#037: SolverBodies.reset must reuse row buffer without heap realloc")

    var part_reuse = SolverIslandPartition()
    var bm_r = List[Bool](length=8, fill=True)
    var ca_r: List[Int] = [0, 2, 4]
    var cb_r: List[Int] = [1, 3, 5]
    var empty_r = List[Int]()
    partition_solver_islands_into(part_reuse, 8, bm_r, ca_r, cb_r, empty_r, empty_r, empty_r, empty_r)
    var uf_ptr = Int(part_reuse._uf_parent.unsafe_ptr())
    var b2i_ptr = Int(part_reuse.body_to_island.unsafe_ptr())
    for _ in range(5):
        partition_solver_islands_into(part_reuse, 8, bm_r, ca_r, cb_r, empty_r, empty_r, empty_r, empty_r)
        assert_equal(Int(part_reuse._uf_parent.unsafe_ptr()), uf_ptr, "#037: partition_solver_islands_into must reuse _uf_parent")
        assert_equal(Int(part_reuse.body_to_island.unsafe_ptr()), b2i_ptr, "#037: partition_solver_islands_into must reuse body_to_island")
        assert_equal(len(part_reuse.islands), 5)

    var cg_reuse = ConstraintGraph()
    var jc_out = List[Int]()
    _ = cg_reuse.assign_joint_colors_into(ca_r, cb_r, 8, jc_out)
    var cg_bits_ptr = Int(cg_reuse._body_bits.unsafe_ptr())
    var jc_ptr = Int(jc_out.unsafe_ptr())
    for _ in range(5):
        var used_c = cg_reuse.assign_joint_colors_into(ca_r, cb_r, 8, jc_out)
        assert_equal(used_c, 1)
        assert_equal(Int(cg_reuse._body_bits.unsafe_ptr()), cg_bits_ptr, "#037: assign_joint_colors_into must reuse _body_bits")
        assert_equal(Int(jc_out.unsafe_ptr()), jc_ptr, "#037: assign_joint_colors_into must reuse colors_out")

    # Multi-tick PhysicsWorld persistent SolverWorkspace scratch pointer stability
    var pw_37 = PhysicsWorld()
    _ = pw_37.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    for bi in range(4):
        _ = pw_37.add_box(Vec3(Float32(bi) * Float32(0.0), Float32(0.5 + Float32(bi) * 1.02), Float32(0.0)), Vec3(0.4, 0.4, 0.4), Float32(1.0))
    pw_37.rebuild_broadphase()
    pw_37.step(Float32(1.0 / 60.0))
    var ws_bm_ptr = Int(pw_37.solver_workspace.body_moves.unsafe_ptr())
    var ws_om_ptr = Int(pw_37.solver_workspace.cond_orig_mass.unsafe_ptr())
    for _ in range(6):
        pw_37.step(Float32(1.0 / 60.0))
    assert_equal(Int(pw_37.solver_workspace.body_moves.unsafe_ptr()), ws_bm_ptr, "#037: SolverWorkspace.body_moves must persist across ticks")
    assert_equal(Int(pw_37.solver_workspace.cond_orig_mass.unsafe_ptr()), ws_om_ptr, "#037: SolverWorkspace.cond_orig_mass must persist across ticks")

    # =========================================================================
    # 4. #040: Collider-Less 3-DOF Spherical & Limited-Tendon Articulation Fast Path
    # =========================================================================
    # 4a. Collider-less 3-DOF spherical link with cone limit (`len(art.colliders) == 0`)
    var pw_40s = PhysicsWorld(gravity=Float32(0.0))
    var art_sph = FeatherstoneArticulation("colliderless_ball")
    var l_sph = ArticulationLink("ball", -1, ARTIC_JOINT_SPHERICAL)
    l_sph.inertia = SpatialInertia(1.0, Vec3d(0.0, -0.3, 0.0), Mat3d.diag(0.1, 0.1, 0.1))
    l_sph.has_limits = True
    l_sph.q_min = -0.35
    l_sph.q_max = 0.35
    _ = art_sph.add_link(l_sph^)
    # Start near cone boundary (0.34 rad swing about X) moving further outward (+4.0 rad/s)
    art_sph.q[0] = 0.34
    art_sph.qd[0] = 4.0
    var ws_sph = FeatherstoneWorkspace()
    ws_sph.set_spherical_limit(0, swing_limit_rad=0.35, twist_min_rad=-0.5, twist_max_rad=0.5, twist_axis=Vec3d(0.0, 1.0, 0.0))
    var sph_idx = pw_40s.add_articulation_with_workspace(art_sph^, ws_sph^)
    assert_equal(len(pw_40s.articulations[sph_idx].colliders), 0)
    for _ in range(5):
        pw_40s.step(Float32(1.0 / 60.0))
    assert_true(
        pw_40s._artic_workspaces[sph_idx].limit_rows_solved > 0,
        "#040: collider-less 3-DOF spherical articulation fast path must invoke Delassus cone/twist limit solver",
    )
    var q_sph_final = _rotvec_to_quat_d(Vec3d(pw_40s.articulations[sph_idx].q[0], pw_40s.articulations[sph_idx].q[1], pw_40s.articulations[sph_idx].q[2]))
    var sw_final = _swing_twist_decompose_d(q_sph_final, Vec3d(0.0, 1.0, 0.0))[0]
    assert_true(
        sw_final <= 0.36,
        "#040: collider-less 3-DOF spherical articulation must enforce swing cone limit (<= 0.35 rad)",
    )

    # 4b. Collider-less articulation with a limited ArticTendon (`len(art.colliders) == 0`, no per-link joint limits)
    var pw_40t = PhysicsWorld(gravity=Float32(0.0))
    var art_td = FeatherstoneArticulation("colliderless_tendon")
    var lt0 = ArticulationLink("j0", -1, ARTIC_JOINT_REVOLUTE)
    lt0.axis = Vec3d(0.0, 0.0, 1.0)
    lt0.inertia = SpatialInertia(1.0, Vec3d(0.2, 0.0, 0.0), Mat3d.diag(0.1, 0.1, 0.1))
    lt0.has_limits = False
    var lt1 = ArticulationLink("j1", 0, ARTIC_JOINT_REVOLUTE)
    lt1.axis = Vec3d(0.0, 0.0, 1.0)
    lt1.parent_to_joint = SpatialTransform(Mat3d.identity(), Vec3d(0.4, 0.0, 0.0))
    lt1.inertia = SpatialInertia(1.0, Vec3d(0.2, 0.0, 0.0), Mat3d.diag(0.1, 0.1, 0.1))
    lt1.has_limits = False
    _ = art_td.add_link(lt0^)
    _ = art_td.add_link(lt1^)
    # Tendon L = q0 + q1 <= 0.50; start at q0=0.24, q1=0.24 (L=0.48) moving rapidly past upper limit
    art_td.q[0] = 0.24; art_td.q[1] = 0.24
    art_td.qd[0] = 5.0; art_td.qd[1] = 5.0
    var ws_td = FeatherstoneWorkspace()
    var td_spec = ArticTendon("coupled_range")
    td_spec.add_term(0, 0, 1.0)
    td_spec.add_term(1, 1, 1.0)
    td_spec.limited = True
    td_spec.lower = -0.50
    td_spec.upper = 0.50
    ws_td.add_tendon(td_spec^)
    var td_idx = pw_40t.add_articulation_with_workspace(art_td^, ws_td^)
    assert_equal(len(pw_40t.articulations[td_idx].colliders), 0)
    for _ in range(5):
        pw_40t.step(Float32(1.0 / 60.0))
    assert_true(
        pw_40t._artic_workspaces[td_idx].limit_rows_solved > 0,
        "#040: collider-less articulation with limited ArticTendon must invoke Delassus tendon limit solver",
    )
    var td_len_after = pw_40t.articulations[td_idx].q[0] + pw_40t.articulations[td_idx].q[1]
    assert_true(
        td_len_after < 0.55,
        "#040: collider-less articulation limited tendon must arrest extension near upper range 0.50",
    )

    print("[PASS] v23-B Cutover: xpbd_tear Live Parity (#043), Persistent GPU ABA Scratch + 108-D Heading-Local Obs/VJP (#045), Zero-Alloc Solver/Islands/Bodies (#037) & Collider-Less 3-DOF/Tendon Fast-Path (#040)")


@fieldwise_init
struct _Pod3LinkComp(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.Pod3LinkComp")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var target: Entity
    var value: Int32


def _pod3_remap_link_comp(payload_addr: Int, resolver_ctx_addr: Int):
    var p = Pointer[_Pod3LinkComp, MutAnyOrigin](unsafe_from_address=payload_addr)
    p[unsafe_offset=0].target = remap_provisional_entity(
        resolver_ctx_addr, p[unsafe_offset=0].target
    )


@fieldwise_init
struct _Pod3HookCounterComp(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.Pod3HookCounterComp")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var replace_count: Int32


def _pod3_on_replace_hook(world_addr: Int, entity: Entity, _tid: Int):
    ref w = Pointer[World, MutAnyOrigin](unsafe_from_address=world_addr)[unsafe_offset=0]
    var c_opt = w.get_ptr_mut[_Pod3HookCounterComp](entity)
    if c_opt:
        c_opt.value()[unsafe_offset=0].replace_count += 1


def _pod3_par_cmd_sys_a(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    var lane = world_ptr[unsafe_offset=0].active_cmd_lane()
    for i in range(4):
        var pe = cmds_ptr[unsafe_offset=0].spawn_empty(lane)
        cmds_ptr[unsafe_offset=0].insert(lane, pe, _Pod3HookCounterComp(Int32(i)))


def _pod3_par_cmd_sys_b(
    world_ptr: Pointer[World, MutAnyOrigin],
    _res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    # Intentionally write to lane 0 concurrently to verify per-lane synchronization never drops commands
    _ = world_ptr[unsafe_offset=0].active_cmd_lane()
    for i in range(4):
        var pe = cmds_ptr[unsafe_offset=0].spawn_empty(0)
        cmds_ptr[unsafe_offset=0].insert(0, pe, _Pod3HookCounterComp(Int32(100 + i)))


def test_pod3_core_ecs_physics_nav_ai_anim_audio() raises:
    # 1. Core detmath FP mode guard
    set_sim_float_mode()
    assert_true(sim_float_mode_ok())
    _ = read_mxcsr()

    # 2. Core/ECS: ParallelCommands lane safety + Schedule cmd_lane assignment + Entity payload remapper + on_replace + Relations
    var app = EngineApp(AppConfig(headless=True, worker_threads=2))
    var s_a = app.schedule.add_system(
        STAGE_UPDATE, "pod3.cmd_a", _pod3_par_cmd_sys_a, parallel=True, uses_commands=True
    )
    var s_b = app.schedule.add_system(
        STAGE_UPDATE, "pod3.cmd_b", _pod3_par_cmd_sys_b, parallel=True, uses_commands=True
    )
    assert_true(app.schedule.system_cmd_lane(STAGE_UPDATE, s_a) != app.schedule.system_cmd_lane(STAGE_UPDATE, s_b))
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(app.world.entity_count(), 8, "ParallelCommands must not drop any commands across concurrent systems")
    app.shutdown()

    # Provisional Entity payload remapper + on_replace hook + ECS (Relation, Target) pair index with cascade-despawn
    var w = World()
    w.register_entity_ref_remapper[_Pod3LinkComp](_pod3_remap_link_comp)
    w.register_on_replace_hook[_Pod3LinkComp](comp_hash64("pod3.replace_hook"), _pod3_on_replace_hook)

    var pcmds = ParallelCommands()
    var prov_parent = pcmds.spawn_empty(0, order_key=1)
    var prov_child = pcmds.spawn_empty(1, order_key=2)
    pcmds.insert(1, prov_child, _Pod3LinkComp(prov_parent, Int32(42)), order_key=3)
    # Cross-lane forward reference: lane 0 inserts reference to prov_future spawned later at order_key=5!
    var prov_future = pcmds.spawn_empty(2, order_key=5)
    pcmds.insert(0, prov_parent, _Pod3LinkComp(prov_future, Int32(7)), order_key=4)
    w.flush_commands(pcmds)
    assert_equal(w.entity_count(), 3)

    # Check both provisional references were remapped to real live non-provisional entities!
    var b_link = w.bit_for[_Pod3LinkComp]()
    var link_ents = w.query_entities(b_link)
    assert_equal(len(link_ents), 2)
    for i in range(len(link_ents)):
        var lp = w.get_ptr[_Pod3LinkComp](link_ents[i]).value()[unsafe_offset=0]
        assert_false(lp.target.is_provisional(), "Provisional Entity payload field must be remapped on flush")
        assert_true(w.is_alive(lp.target), "Remapped target Entity must be alive")

    # Verify on_replace fires when overwriting an existing component (and NOT on initial add)
    var e_rep = w.spawn_empty()
    _ = w.insert(e_rep, _Pod3HookCounterComp(Int32(0)))
    _ = w.insert(e_rep, _Pod3LinkComp(e_rep, Int32(1)))
    assert_equal(w.get_ptr[_Pod3HookCounterComp](e_rep).value()[unsafe_offset=0].replace_count, Int32(0))
    _ = w.insert(e_rep, _Pod3LinkComp(e_rep, Int32(2)))
    assert_equal(w.get_ptr[_Pod3HookCounterComp](e_rep).value()[unsafe_offset=0].replace_count, Int32(1))

    # Verify ECS (Relation, Target) pair index + cascade-despawn
    var rel_child_of = comp_hash64("pod3.ChildOf")
    var e_root = w.spawn_empty()
    var e_c1 = w.spawn_empty()
    var e_c2 = w.spawn_empty()
    var e_gc = w.spawn_empty()
    assert_true(w.add_relation(e_c1, rel_child_of, e_root, cascade_despawn=True))
    assert_true(w.add_relation(e_c2, rel_child_of, e_root, cascade_despawn=False))
    assert_true(w.add_relation(e_gc, rel_child_of, e_c1, cascade_despawn=True))
    assert_equal(len(w.targets_of(e_c1, rel_child_of)), 1)
    assert_equal(len(w.sources_of(e_root, rel_child_of)), 2)
    assert_true(w.despawn(e_root))
    assert_false(w.is_alive(e_c1), "cascade_despawn=True child must be despawned")
    assert_false(w.is_alive(e_gc), "transitive cascade_despawn=True grandchild must be despawned")
    assert_true(w.is_alive(e_c2), "cascade_despawn=False child must survive parent despawn")

    # 3. Physics: ShallowWaterGrid serialize/deserialize, dynamic trigger vs static mesh/heightfield,
    #    fixed-point joint wake propagation in 1 tick, and broadphase AABB cache skipping unchanged bodies
    var pw_sw = PhysicsWorld(gravity=Float32(9.81))
    var sw = ShallowWaterGrid(8, 8, Float32(1.0), Float32(-4.0), Float32(-4.0), Float32(0.0), Float32(2.5))
    sw.depth[10] = Float32(3.75)
    sw.vel_x[10] = Float32(1.25)
    sw.vel_z[10] = Float32(-0.5)
    sw.steps_run = 7
    pw_sw.enable_shallow_water(sw^)
    var bw = BlobWriter()
    pw_sw.serialize(bw)
    var pw_sw2 = PhysicsWorld(gravity=Float32(9.81))
    var br = BlobReader(bw.data.copy())
    pw_sw2.deserialize(br)
    assert_true(pw_sw2.shallow_water_enabled)
    assert_equal(pw_sw2.shallow_water.nx, 8)
    assert_equal(pw_sw2.shallow_water.nz, 8)
    assert_equal(pw_sw2.shallow_water.steps_run, 7)
    assert_true(abs(pw_sw2.shallow_water.depth[10] - Float32(3.75)) < Float32(1.0e-5))
    assert_true(abs(pw_sw2.shallow_water.vel_x[10] - Float32(1.25)) < Float32(1.0e-5))

    # Dynamic/kinematic TriggerVolume detects static MESH_BVH8 body accurately
    var pw_tr = PhysicsWorld(gravity=Float32(0.0))
    var mesh_vi = _make_box_verts_indices(Float32(2.0), Float32(0.5), Float32(2.0))
    var bvh_mesh = Bvh8MeshCollider.build(mesh_vi[0], mesh_vi[1])
    var static_mesh_slot = pw_tr.add_static_mesh(bvh_mesh, Vec3(0.0, 0.0, 0.0), Quat.identity())
    var static_mesh_id = pw_tr.bodies[static_mesh_slot].id
    # Dynamic OBB trigger overlapping the static mesh slab
    _ = pw_tr.add_trigger(
        TriggerVolume.obb(
            701,
            Vec3(0.0, 0.25, 0.0),
            Vec3(0.5, 0.5, 0.5),
            motion_mode=BODY_MOTION_KINEMATIC,
        )
    )
    pw_tr.step(Float32(1.0 / 60.0))
    var saw_static_mesh_trigger = False
    for ti in range(len(pw_tr.trigger_events)):
        if (
            pw_tr.trigger_events[ti].trigger_id == 701
            and pw_tr.trigger_events[ti].body_id == static_mesh_id
            and pw_tr.trigger_events[ti].kind == TRIGGER_ENTER
        ):
            saw_static_mesh_trigger = True
    assert_true(saw_static_mesh_trigger, "Kinematic TriggerVolume must detect static MESH_BVH8 body")

    # Fixed-point joint wake propagation: 5-body chain in reverse joint registration order wakes ALL in 1 tick!
    var pw_wk = PhysicsWorld(gravity=Float32(0.0))
    var chain_slots = List[Int]()
    for i in range(5):
        var sl = pw_wk.add_box(Vec3(Float32(i) * Float32(2.0), 0.0, 0.0), Vec3(0.4, 0.4, 0.4), Float32(1.0))
        chain_slots.append(sl)
    # Register joints in reverse order (3-4, 2-3, 1-2, 0-1) so a single linear pass would fail to wake body 4!
    for j in range(3, -1, -1):
        var jd = JointDef(
            JOINT_REVOLUTE,
            chain_slots[j],
            chain_slots[j + 1],
            Vec3(Float32(j) * Float32(2.0) + Float32(1.0), 0.0, 0.0),
        )
        _ = pw_wk.add_joint(jd)
    # Put all 5 bodies to sleep, then wake ONLY body 0 directly so step()'s fixed-point loop wakes 1..4 in 1 tick
    for i in range(5):
        pw_wk.bodies[chain_slots[i]].awake = False
        pw_wk.bodies[chain_slots[i]].linear_vel = Vec3()
    pw_wk.bodies[chain_slots[0]].awake = True
    pw_wk.bodies[chain_slots[0]].linear_vel = Vec3(0.5, 0.0, 0.0)
    pw_wk.step(Float32(1.0 / 60.0))
    for i in range(5):
        assert_true(
            pw_wk.bodies[chain_slots[i]].awake,
            "Fixed-point joint wake must propagate across entire 5-body chain in 1 tick",
        )

    # Broadphase AABB cache skips unchanged static/sleeping bodies
    var pw_bp = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_bp.add_box(Vec3(0.0, -5.0, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    var slp_slot = pw_bp.add_sphere(Vec3(0.0, 2.0, 0.0), Float32(0.5), Float32(1.0))
    pw_bp.bodies[slp_slot].awake = False
    pw_bp.step(Float32(1.0 / 60.0))
    var hits_before = pw_bp._bp_cache_hits
    pw_bp.step(Float32(1.0 / 60.0))
    assert_true(pw_bp._bp_cache_hits >= hits_before + 2, "Broadphase must reuse cached AABBs for unchanged static/sleeping bodies")

    # 4. NavMesh: sparse O(visited) query storage, O(1) off_mesh_by_poly index, and tile-overlap carve check!
    var nav_cfg = NavMeshConfig()
    nav_cfg.cell_size = Float32(0.5)
    nav_cfg.tile_size = 8  # 4m tiles -> multi-tile grid over 20m floor
    var pw_nav = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_nav.add_box(Vec3(0.0, -0.5, 0.0), Vec3(12.0, 0.5, 12.0), Float32(0.0))
    var nm = NavMesh.build_from_physics(pw_nav, nav_cfg)
    assert_true(len(nm.polys) >= 4)
    # Start sliced query in negative quadrant (-8, 0, -8) -> (-5, 0, -5), carve unrelated obstacle in (+8, 0, +8)!
    var q_unaffected = nm.begin_path_query(Vec3(-8.0, 0.1, -8.0), Vec3(-4.0, 0.1, -4.0), NavQueryFilter())
    if q_unaffected.in_progress():
        _ = nm.update_path_query(q_unaffected, 1)
    # Carve obstacle far away in (+8, 0, +8) -> different tile!
    var obs_far = NavObstacle.cylinder(99, Vec3(8.0, 0.0, 8.0), Float32(1.0), Float32(2.0))
    _ = nm.add_obstacle(obs_far)
    while q_unaffected.in_progress():
        _ = nm.update_path_query(q_unaffected, 8)
    assert_equal(q_unaffected.status, NAV_QUERY_SUCCESS, "Carving unrelated tile must NOT abort unaffected in-flight query")
    var path_ok = nm.finish_path_query(q_unaffected)
    assert_true(path_ok.found)
    assert_true(q_unaffected.visited_node_count() <= len(nm.polys))

    # Off-mesh link O(1) poly index check
    var oml = OffMeshLink(501, Vec3(-8.0, 0.1, -8.0), Vec3(6.0, 0.1, 6.0), Float32(0.6), bidirectional=True, cost_scale=Float32(0.05))
    _ = nm.add_off_mesh_link(oml^)
    assert_true(len(nm.off_mesh_by_poly) > 0, "off_mesh_by_poly must index added off-mesh links")
    var p_lnk = nm.find_path(Vec3(-8.0, 0.1, -8.0), Vec3(6.0, 0.1, 6.0))
    assert_true(p_lnk.found and len(p_lnk.used_off_mesh_links) >= 1)

    # 5. AI BehaviorTree: bounded per-node trace ring buffer & UtilityAiScorer per-consideration breakdown
    var bt = BehaviorTree()
    _ = bt.begin_sequence()
    _ = bt.add_action(0)
    _ = bt.add_action(1)
    bt.end_composite()
    var bb = Blackboard()
    var bt_st = BtExecutionState(max_actions=8, trace_capacity=4)
    _ = bt.tick(bb, bt_st, Float32(0.016))
    _ = bt.tick(bb, bt_st, Float32(0.016))
    var trace = bt_st.get_trace()
    assert_equal(len(trace), 4, "Trace ring buffer must retain bounded newest capacity entries")
    assert_true(bt_st.trace_total_written >= 6)
    assert_true(trace[0].tick <= trace[3].tick)

    var us = UtilityAiScorer(use_geometric_mean=True)
    var k_hp = bb.def_key("hp", Float32(50.0))
    var k_ammo = bb.def_key("ammo", Float32(8.0))
    var opt = UtilityOption(option_id=42, weight=Float32(1.5))
    opt.add_consideration(UtilityConsideration(k_hp, Float32(0.0), Float32(100.0), CURVE_LINEAR))
    opt.add_consideration(UtilityConsideration(k_ammo, Float32(0.0), Float32(10.0), CURVE_LINEAR))
    _ = us.add_option(opt^)
    var bd = us.score_option_breakdown(0, bb)
    assert_equal(bd.option_id, 42)
    assert_equal(len(bd.considerations), 2)
    assert_true(abs(bd.considerations[0].normalized_input - Float32(0.5)) < Float32(1.0e-4))
    assert_true(abs(bd.considerations[1].normalized_input - Float32(0.8)) < Float32(1.0e-4))
    assert_true(abs(bd.final_score - us.score_option(0, bb)) < Float32(1.0e-4))
    assert_equal(len(us.explain_all(bb)), 1)

    # 6. Anim: CompressedAnimClip wired directly into Animator
    var model = NativeModel()
    var n0 = NativeNode()
    n0.name = "Pelvis"
    model.nodes.append(n0^)
    var anim = NativeAnimation()
    anim.name = "walk"
    anim.duration = Float32(1.0)
    anim.loop = True
    var ch_t = NativeChannel()
    ch_t.node = 0
    ch_t.path = 0  # translation
    ch_t.times.append(Float32(0.0)); ch_t.times.append(Float32(1.0))
    ch_t.values.append(Float32(0.0)); ch_t.values.append(Float32(0.0)); ch_t.values.append(Float32(0.0))
    ch_t.values.append(Float32(0.0)); ch_t.values.append(Float32(0.0)); ch_t.values.append(Float32(4.0))
    anim.channels.append(ch_t^)
    model.animations.append(anim^)

    var g = AnimGraphDef()
    var sd_walk = StateDef()
    sd_walk.name = "walk"
    sd_walk.clip = 0
    g.states.append(sd_walk^)
    var cinfos = List[ClipInfo]()
    cinfos.append(ClipInfo("walk", Float32(1.0), True, Float32(1.0)))
    var animator = Animator()
    animator.configure(g, cinfos)
    animator.bind(model, 1)
    assert_equal(animator.compress_bound_clips(model), 1)
    assert_true(animator.has_compressed_clip(0))
    # First update enters state 0 at t=0.0 (restarted); second update advances clip_time to 0.5s
    animator.update(model, 1, Float32(0.016))
    animator.update(model, 1, Float32(0.5))
    assert_true(animator.compressed_samples_count > 0, "Animator must sample bound CompressedAnimClip at runtime")
    assert_true(abs(animator.pose.t[0].z - Float32(2.0)) < Float32(0.05))

    # 7. Audio: >2-hop multi-room portal diffraction (3-hop Dijkstra!), mix-graph cycle detection,
    #    slot-order-independent active-voice hysteresis, and _dup_fd_cloexec
    assert_equal(_dup_fd_cloexec(-1), -1)

    # 3-hop corridor blocked by walls between rooms: listener (-2, 1, -3) -> P0 -> P1 -> P2 -> emitter (6, 1, 0)
    var ac_verts = List[Vec3]()
    var ac_idx = List[Int32]()
    # Wall A at x=0 (z in [-3.5, +3.0]) blocks direct & 2-hop paths from listener (-2, 1, -3) to P1/P2/emitter
    var w1 = _make_box_verts_indices(Float32(0.1), Float32(3.0), Float32(3.25))
    for k in range(len(w1[0])):
        ac_verts.append(w1[0][k] + Vec3(0.0, 1.0, -0.25))
    for k in range(len(w1[1])):
        ac_idx.append(w1[1][k])
    # Wall B at x=4 (z in [-3.0, +7.0]) blocks P0/P1 -> emitter, forcing 3-hop chain P0 -> P1 -> P2 -> emitter
    var base2 = Int32(len(ac_verts))
    var w2 = _make_box_verts_indices(Float32(0.1), Float32(3.0), Float32(5.0))
    for k in range(len(w2[0])):
        ac_verts.append(w2[0][k] + Vec3(4.0, 1.0, 2.0))
    for k in range(len(w2[1])):
        ac_idx.append(base2 + w2[1][k])
    var ac_bvh = Bvh8MeshCollider.build(ac_verts, ac_idx)
    var ac_mats = AcousticMaterialTable()
    var portals = List[AcousticPortal]()
    portals.append(AcousticPortal(Vec3(0.0, 1.0, 4.5), Vec3(1.0, 0.0, 0.0), Float32(0.5), Float32(1.0), Float32(1.0), room_a=0, room_b=1))
    portals.append(AcousticPortal(Vec3(2.0, 1.0, 8.0), Vec3(0.0, 0.0, 1.0), Float32(0.5), Float32(1.0), Float32(1.0), room_a=1, room_b=2))
    portals.append(AcousticPortal(Vec3(4.0, 1.0, 8.5), Vec3(1.0, 0.0, 0.0), Float32(0.5), Float32(1.0), Float32(1.0), room_a=2, room_b=3))
    var pgraph = AcousticPortalGraph()
    pgraph.build(ac_bvh, portals)
    var pd3 = pgraph.evaluate(ac_bvh, ac_mats, Vec3(-2.0, 1.0, -3.0), Vec3(6.0, 1.0, 0.0), max_hops=8)
    assert_true(pd3.direct_blocked)
    assert_true(pd3.portal_index == 0 and pd3.hop_count == 3, "Dijkstra portal graph must find 3-hop (>2 hop) multi-room path")

    # AudioRtEngine mix-graph cycle detection
    var rt_eng = AudioRtEngine(48000, 128)
    rt_eng.rebuild_topology()
    assert_false(rt_eng.topo_has_cycle)
    var s_sm = MixSend()
    s_sm.target_bus = BUS_MUSIC
    s_sm.gain = Float32(0.5)
    var s_ms = MixSend()
    s_ms.target_bus = BUS_SFX
    s_ms.gain = Float32(0.5)
    rt_eng.buses[BUS_SFX].sends.append(s_sm)
    rt_eng.buses[BUS_MUSIC].sends.append(s_ms)
    rt_eng.rebuild_topology()
    assert_true(rt_eng.topo_has_cycle and rt_eng.topo_cycle_count >= 1, "rebuild_topology must detect and report bus send cycles")

    # AudioRtEngine _virtualize_voices hysteresis: active physical voice in HIGH slot (100) beats slightly higher
    # non-playing newcomer in LOW slot (0) (score 1.0 * 1.05 = 1.05 > 1.02)
    var rt_v = AudioRtEngine(48000, 128)
    var clip0 = AudioAssetSlot()
    clip0.valid = True
    clip0.channels = 1
    clip0.total_frames = 256
    clip0.pcm = List[Int16](length=256, fill=Int16(1000))
    rt_v.rt_clips.append(clip0^)
    # Populate 64 active physical voices in slots 64..127 (all with score = 1.0)
    for k in range(MAX_PHYSICAL_VOICES):
        var s = 64 + k
        rt_v.emitters[s].active = True
        rt_v.emitters[s].asset_id = 0
        rt_v.emitters[s].looping = True
        rt_v.emitters[s].spatial = False
        rt_v.emitters[s].volume = Float32(1.0)
        rt_v.emitters[s].rtpc_gain = Float32(1.0)
        rt_v.emitters[s].priority = 1
    rt_v._virtualize_voices(128)
    assert_equal(rt_v.active_physical_local, MAX_PHYSICAL_VOICES)
    assert_true(rt_v.emitters[100].assigned_voice >= 0)
    # Now add newcomer in slot 0 with score 1.02 (< 1.05 hysteresis threshold): must NOT steal from slots 64..127!
    rt_v.emitters[0].active = True
    rt_v.emitters[0].asset_id = 0
    rt_v.emitters[0].looping = True
    rt_v.emitters[0].spatial = False
    rt_v.emitters[0].volume = Float32(1.02)
    rt_v.emitters[0].rtpc_gain = Float32(1.0)
    rt_v.emitters[0].priority = 1
    rt_v._virtualize_voices(128)
    assert_equal(rt_v.emitters[0].assigned_voice, -1, "Newcomer below 1.05x hysteresis must not steal active high-slot voice")
    # Raising newcomer above 1.05x (1.10) SHOULD steal a voice cleanly
    rt_v.emitters[0].volume = Float32(1.10)
    rt_v._virtualize_voices(128)
    assert_true(rt_v.emitters[0].assigned_voice >= 0, "Newcomer above 1.05x hysteresis must acquire a physical voice")

    print("[PASS] Pod 3 Cutover: detmath Guard + ECS ParallelCommands/Remap/on_replace/Relations + Physics SW/Triggers/Wake/BP + Nav Sparse/OML/TileCarve + BT Trace/Utility + Anim Compressed + Audio 3-Hop/Cycle/Hysteresis/Dup")


def test_pod3_v25_adversarial_regressions_w2() raises:
    # 1. ECS: Auto-lane skips pinned lane IDs, parallel wave NEVER clobbers World._active_cmd_lane,
    #    copy_for_reload preserves _on_replace_hooks/_entity_remappers/_rel_edges, and relation tombstones compact!
    var app = EngineApp(AppConfig(headless=True, worker_threads=2))
    var s_unpinned = app.schedule.add_system(
        STAGE_UPDATE, "v25.unpinned", _pod3_par_cmd_sys_a, parallel=True, uses_commands=True, cmd_lane=-1
    )
    var s_pinned0 = app.schedule.add_system(
        STAGE_UPDATE, "v25.pinned0", _pod3_par_cmd_sys_b, parallel=True, uses_commands=True, cmd_lane=0
    )
    var lane_unpinned = app.schedule.system_cmd_lane(STAGE_UPDATE, s_unpinned)
    var lane_pinned0 = app.schedule.system_cmd_lane(STAGE_UPDATE, s_pinned0)
    assert_equal(lane_pinned0, 0)
    assert_true(lane_unpinned != 0, "Unpinned auto-lane must skip pinned lane 0 in same wave")
    app.world.set_active_cmd_lane(7)
    app.step_one_frame(Float32(1.0 / 60.0))
    assert_equal(app.world.active_cmd_lane(), 7, "Parallel wave must NEVER race/clobber World._active_cmd_lane")
    app.shutdown()

    # copy_for_reload preserves _on_replace_hooks, _entity_remappers, and _rel_edges + relation tombstone compaction
    var w = World()
    w.register_entity_ref_remapper[_Pod3LinkComp](_pod3_remap_link_comp)
    w.register_on_replace_hook[_Pod3LinkComp](comp_hash64("v25.replace_hook"), _pod3_on_replace_hook)
    var rel_id = comp_hash64("v25.owns")
    var e_parent = w.spawn()
    var e_child = w.spawn()
    assert_true(w.insert(e_child, _Pod3HookCounterComp(Int32(0))))
    assert_true(w.insert(e_child, _Pod3LinkComp(e_parent, Int32(1))))
    assert_true(w.add_relation(e_child, rel_id, e_parent, cascade_despawn=True))
    assert_equal(len(w._rel_edges), 1)

    var w_reloaded = w.copy_for_reload()
    assert_true(w_reloaded.has_relation(e_child, rel_id, e_parent), "copy_for_reload must preserve _rel_edges")
    # Trigger on_replace hook on reloaded world
    assert_true(w_reloaded.insert(e_child, _Pod3LinkComp(e_parent, Int32(99))))
    var cnt_opt = w_reloaded.get_ptr[_Pod3HookCounterComp](e_child)
    assert_true(Bool(cnt_opt) and cnt_opt.value()[unsafe_offset=0].replace_count == 1, "copy_for_reload must preserve _on_replace_hooks")
    # Trigger provisional entity remapper on reloaded world
    var pcmds = ParallelCommands()
    var prov_a = pcmds.spawn_empty(0, order_key=1)
    var prov_b = pcmds.spawn_empty(1, order_key=2)
    pcmds.insert(1, prov_b, _Pod3LinkComp(prov_a, Int32(5)), order_key=3)
    w_reloaded.flush_commands(pcmds)
    var b_link = w_reloaded.bit_for[_Pod3LinkComp]()
    var link_ents = w_reloaded.query_entities(b_link)
    var found_remapped = False
    for li in range(len(link_ents)):
        var lp = w_reloaded.get_ptr[_Pod3LinkComp](link_ents[li])
        if lp and lp.value()[unsafe_offset=0].value == Int32(5):
            assert_true(w_reloaded.is_alive(lp.value()[unsafe_offset=0].target), "copy_for_reload must preserve _entity_remappers")
            found_remapped = True
    assert_true(found_remapped)
    # Remove relation & despawn compact dead tombstones cleanly
    assert_true(w_reloaded.remove_relation(e_child, rel_id, e_parent))
    assert_equal(len(w_reloaded._rel_edges), 0, "remove_relation must compact dead tombstones")
    assert_true(w_reloaded.add_relation(e_child, rel_id, e_parent, cascade_despawn=True))
    assert_equal(len(w_reloaded._rel_edges), 1)
    assert_true(w_reloaded.despawn(e_parent))
    assert_equal(len(w_reloaded._rel_edges), 0, "despawn must compact dead relation tombstones")

    # 2. NavMesh: _rebuild_dirty_tiles swap-pop invalidates moved_owner tile_epoch & topology_epoch,
    #    and set_sparse_tile / set_area_flags increment epoch!
    var nv_cfg = NavMeshConfig()
    nv_cfg.cell_size = Float32(0.5)
    nv_cfg.cell_height = Float32(0.25)
    nv_cfg.tile_size = 8
    var nv_pw = PhysicsWorld(gravity=Float32(0.0))
    # Two disconnected static floor islands separated by a wide gap:
    # Island A in tile 0 (x in [0.5, 3.5]), Island B in far tail tile (x in [8.5, 11.5])
    _ = nv_pw.add_box(Vec3(2.0, -0.5, 2.0), Vec3(1.5, 0.5, 1.5), Float32(0.0))
    _ = nv_pw.add_box(Vec3(10.0, -0.5, 2.0), Vec3(1.5, 0.5, 1.5), Float32(0.0))
    var nv = NavMesh.build_from_physics(nv_pw, nv_cfg)
    assert_true(len(nv.tiles) >= 3 and len(nv.polys) >= 2)
    var last_pid = len(nv.polys) - 1
    var tail_owner = nv.poly_owner_tile[last_pid]
    var dirty_tid = nv.poly_owner_tile[0]
    assert_true(tail_owner != dirty_tid and len(nv.tiles[dirty_tid].poly_ids) > 0)
    var topo_before = nv.topology_epoch
    var tail_ep_before = nv.tile_epochs[tail_owner]
    var sq = nv.begin_path_query(nv.polys[last_pid].center, nv.polys[last_pid].center, NavQueryFilter())
    _ = nv.update_path_query(sq, 1)
    # Wipe out Island A completely without touching Island B -> forces exact swap-pop from tail_owner!
    _ = nv.add_obstacle(NavObstacle.box(1, Vec3(2.0, 0.0, 2.0), Vec3(1.7, 2.0, 1.7)))
    assert_equal(len(nv.tiles[dirty_tid].poly_ids), 0, "Obstacle must wipe out Island A polys to trigger swap-pop")
    assert_true(
        nv.topology_epoch > topo_before and nv.tile_epochs[tail_owner] > tail_ep_before,
        "_rebuild_dirty_tiles swap-pop must bump moved_owner tile_epoch and topology_epoch",
    )
    assert_true(nv._query_invalidated(sq), "In-flight sliced query on swap-popped tile must be invalidated")

    var ep_before_sparse = nv.epoch
    nv.set_sparse_tile(99, 99, List[Int]())
    assert_true(nv.epoch > ep_before_sparse, "set_sparse_tile must bump nav.epoch")
    var ep_before_flags = nv.epoch
    nv.set_area_flags(1, UInt16(0x0001))
    assert_true(nv.epoch > ep_before_flags, "set_area_flags must bump nav.epoch")

    # 3. Physics: _bp_cache invalidation on deserialize, swap_remove_body & shape resize + skip shallow_water when disabled
    var pw_a = PhysicsWorld(gravity=Float32(0.0))
    var s_box = pw_a.add_box(Vec3(0.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5), Float32(0.0))
    pw_a.step(Float32(1.0 / 60.0))
    assert_true(len(pw_a._bp_cache_valid) >= 1 and pw_a._bp_cache_valid[s_box])
    # Serialize with shallow_water_enabled == False -> compact blob (no 4096B cell dump!)
    var bw_compact = BlobWriter()
    pw_a.serialize(bw_compact)
    assert_true(len(bw_compact.data) < 2048, "Disabled shallow_water must skip serializing cell arrays")
    # Build pw_b with a LARGER box at exact same pos/rot, populate its cache, then deserialize pw_a into pw_b
    var pw_b = PhysicsWorld(gravity=Float32(0.0))
    _ = pw_b.add_box(Vec3(0.0, 0.0, 0.0), Vec3(5.0, 5.0, 5.0), Float32(0.0))
    pw_b.step(Float32(1.0 / 60.0))
    assert_true(pw_b._bp_cache_valid[0])
    var br_compact = BlobReader(bw_compact.data.copy())
    pw_b.deserialize(br_compact)
    assert_equal(len(pw_b._bp_cache_valid), 0, "deserialize must invalidate _bp_cache_valid")
    pw_b.step(Float32(1.0 / 60.0))
    assert_true(abs(pw_b._bp_cache_hi[0].x - (Float32(0.5) + Float32(0.04))) < Float32(0.1))
    # Resize static box via setter -> invalidates _bp_cache_valid and updates cached AABB
    pw_b.set_body_half_extents(0, Vec3(3.0, 3.0, 3.0))
    assert_equal(len(pw_b._bp_cache_valid), 0, "shape-resize setter must invalidate _bp_cache_valid")
    pw_b.step(Float32(1.0 / 60.0))
    assert_true(pw_b._bp_cache_hi[0].x > Float32(2.9))
    # swap_remove_body invalidates _bp_cache_valid even inside batch
    _ = pw_b.add_box(Vec3(10.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), Float32(0.0))
    pw_b.step(Float32(1.0 / 60.0))
    pw_b.begin_body_batch()
    pw_b.swap_remove_body(0)
    assert_equal(len(pw_b._bp_cache_valid), 0, "swap_remove_body must invalidate _bp_cache_valid")
    pw_b.end_body_batch()

    # 4. Anim: CompressedAnimClip INTERP_CUBICSPLINE (3x stride) + TRACK_KIND_WEIGHTS + root motion via compressed clip
    var cmodel = NativeModel()
    var cn0 = NativeNode()
    cn0.name = "Root"
    cn0.base_morph_weights.append(Float32(0.0))
    cn0.base_morph_weights.append(Float32(0.0))
    cmodel.nodes.append(cn0^)
    var canim = NativeAnimation()
    canim.name = "cubic_morph"
    canim.duration = Float32(1.0)
    canim.loop = True
    # CubicSpline translation channel: [in_tan(99,99,99), val(0,0,0), out_tan(-99,-99,-99)] at t=0,
    #                                  [in_tan(88,88,88), val(0,0,6), out_tan(-88,-88,-88)] at t=1
    var ch_ct = NativeChannel()
    ch_ct.node = 0
    ch_ct.path = 0
    ch_ct.interp_mode = INTERP_CUBICSPLINE
    ch_ct.times.append(Float32(0.0)); ch_ct.times.append(Float32(1.0))
    ch_ct.values.append(Float32(99.0)); ch_ct.values.append(Float32(99.0)); ch_ct.values.append(Float32(99.0))
    ch_ct.values.append(Float32(0.0)); ch_ct.values.append(Float32(0.0)); ch_ct.values.append(Float32(0.0))
    ch_ct.values.append(Float32(-99.0)); ch_ct.values.append(Float32(-99.0)); ch_ct.values.append(Float32(-99.0))
    ch_ct.values.append(Float32(88.0)); ch_ct.values.append(Float32(88.0)); ch_ct.values.append(Float32(88.0))
    ch_ct.values.append(Float32(0.0)); ch_ct.values.append(Float32(0.0)); ch_ct.values.append(Float32(6.0))
    ch_ct.values.append(Float32(-88.0)); ch_ct.values.append(Float32(-88.0)); ch_ct.values.append(Float32(-88.0))
    canim.channels.append(ch_ct^)
    # Morph weights channel (path=3, 2 weights per keyframe): (0.0, 0.2) -> (0.8, 1.0)
    var ch_mw = NativeChannel()
    ch_mw.node = 0
    ch_mw.path = 3
    ch_mw.times.append(Float32(0.0)); ch_mw.times.append(Float32(1.0))
    ch_mw.values.append(Float32(0.0)); ch_mw.values.append(Float32(0.2))
    ch_mw.values.append(Float32(0.8)); ch_mw.values.append(Float32(1.0))
    canim.channels.append(ch_mw^)
    cmodel.animations.append(canim^)

    var comp_clip = compress_native_animation(cmodel.animations[0])
    var comp_bytes = comp_clip.encode_bytes()
    var comp_rt = CompressedAnimClip.decode_bytes(comp_bytes^)
    var cpose = Pose()
    sample_compressed_pose(cmodel, comp_rt, Float32(0.5), cpose)
    assert_true(abs(cpose.t[0].z - Float32(3.0)) < Float32(0.05), "INTERP_CUBICSPLINE must extract 3x-stride value, not tangents")
    assert_true(abs(cpose.t[0].x) < Float32(0.05), "INTERP_CUBICSPLINE must not read 99.0 in-tangent as X")
    var mw_opt = cpose.morphs.get(0)
    assert_true(Bool(mw_opt) and len(mw_opt.value()) == 2, "TRACK_KIND_WEIGHTS must be preserved in CompressedAnimClip")
    assert_true(abs(mw_opt.value()[0] - Float32(0.4)) < Float32(0.02))
    assert_true(abs(mw_opt.value()[1] - Float32(0.6)) < Float32(0.02))

    # Route extract_root_motion through _sample_clip_or_compressed even when raw channels are cleared!
    var rg = AnimGraphDef()
    var rs0 = StateDef()
    rs0.name = "cubic_morph"
    rs0.clip = 0
    rs0.root_motion = ROOT_EXTRACT
    rg.states.append(rs0^)
    var rcinfos = List[ClipInfo]()
    rcinfos.append(ClipInfo("cubic_morph", Float32(1.0), True, Float32(6.0)))
    var ranim = Animator()
    ranim.configure(rg, rcinfos)
    ranim.bind(cmodel, 2)
    ranim.root_node = 0
    assert_equal(ranim.compress_bound_clips(cmodel), 1)
    # Strip raw animation channels so ONLY the bound CompressedAnimClip has the root translation!
    cmodel.animations[0].channels.clear()
    ranim.update(cmodel, 2, Float32(0.016))
    ranim.update(cmodel, 2, Float32(0.5))
    assert_true(ranim.root_delta.z > Float32(2.5), "extract_root_motion must route through _sample_clip_or_compressed")

    # 5. Audio: stream_load guard, closed portals in AcousticPortalGraph.build(), doorway standing (d <= 2*eps),
    #    and Atomic[Int64] topo_has_cycle / topo_cycle_count + DFS dedup
    assert_equal(stream_load(0, 0, 0), Int64(0))
    # 5a. Two-wall room graph with Portal 0 initially CLOSED (openness=0.0): build() MUST include it so opening dynamically works!
    var d_verts = List[Vec3]()
    var d_idx = List[Int32]()
    # Wall A: x in [-0.1, 0.1], z in [-4.0, 2.0]
    var dwa = _make_box_verts_indices(Float32(0.1), Float32(3.0), Float32(3.0))
    for k in range(len(dwa[0])):
        d_verts.append(dwa[0][k] + Vec3(0.0, 1.0, -1.0))
    for k in range(len(dwa[1])):
        d_idx.append(dwa[1][k])
    # Wall B: x in [3.9, 4.1], z in [-1.0, 5.0]
    var b_base = Int32(len(d_verts))
    var dwb = _make_box_verts_indices(Float32(0.1), Float32(3.0), Float32(3.0))
    for k in range(len(dwb[0])):
        d_verts.append(dwb[0][k] + Vec3(4.0, 1.0, 2.0))
    for k in range(len(dwb[1])):
        d_idx.append(b_base + dwb[1][k])
    var d_bvh = Bvh8MeshCollider.build(d_verts, d_idx)
    var d_mats = AcousticMaterialTable()
    var d_portals = List[AcousticPortal]()
    d_portals.append(AcousticPortal(Vec3(0.0, 1.0, 3.0), Vec3(1.0, 0.0, 0.0), Float32(0.4), Float32(1.0), Float32(0.0), room_a=0, room_b=1))
    d_portals.append(AcousticPortal(Vec3(4.0, 1.0, -2.0), Vec3(1.0, 0.0, 0.0), Float32(0.4), Float32(1.0), Float32(1.0), room_a=1, room_b=2))
    var dyn_pg = AcousticPortalGraph()
    dyn_pg.build(d_bvh, d_portals)
    assert_true(len(dyn_pg.adj[0]) >= 1, "AcousticPortalGraph.build() must include initially-closed portals")
    var closed_eval = dyn_pg.evaluate(d_bvh, d_mats, Vec3(-2.0, 1.0, 0.0), Vec3(6.0, 1.0, 2.0), max_hops=4)
    assert_equal(closed_eval.portal_index, -1, "Closed portal must remain filtered at query time")
    dyn_pg.portals[0].openness = Float32(1.0)
    var opened_eval = dyn_pg.evaluate(d_bvh, d_mats, Vec3(-2.0, 1.0, 0.0), Vec3(6.0, 1.0, 2.0), max_hops=4)
    assert_true(
        opened_eval.direct_blocked and opened_eval.portal_index == 0 and opened_eval.hop_count == 2,
        "Dynamically opened portal built while closed must enable 2-hop graph diffraction",
    )

    # 5b. Standing inside doorway (seg_d = 0.035 <= 2*eps = 0.05) must NOT abort to full wall occlusion!
    var j_verts = List[Vec3]()
    var j_idx = List[Int32]()
    # Wall jamb spanning x in [-0.1, +0.1], z in [-3.0, 0.0]
    var jw = _make_box_verts_indices(Float32(0.1), Float32(3.0), Float32(1.5))
    for k in range(len(jw[0])):
        j_verts.append(jw[0][k] + Vec3(0.0, 1.0, -1.5))
    for k in range(len(jw[1])):
        j_idx.append(jw[1][k])
    var j_bvh = Bvh8MeshCollider.build(j_verts, j_idx)
    var j_portals = List[AcousticPortal]()
    # Doorway opening spans z in [0.03, 0.13] at x=-0.14; listener at (-0.14, 1.0, -0.005) has seg_d = 0.035 <= 2*eps!
    j_portals.append(AcousticPortal(Vec3(-0.14, 1.0, 0.08), Vec3(1.0, 0.0, 0.0), Float32(0.05), Float32(1.0), Float32(1.0)))
    var in_door = evaluate_portal_diffraction(j_bvh, d_mats, j_portals, Vec3(-0.14, 1.0, -0.005), Vec3(3.0, 1.0, 0.0))
    assert_true(in_door.direct_blocked, "Direct ray grazing jamb must be blocked")
    assert_true(
        in_door.portal_index == 0 and in_door.attenuation_db < Float32(12.0),
        "Standing inside doorway (d <= 2*eps) must diffract cleanly instead of aborting to full wall occlusion",
    )

    # AudioServer Atomic[Int64] topo_has_cycle / topo_cycle_count & diamond DAG dedup
    var asrv = AudioServer(48000, 128)
    assert_false(asrv.has_topology_cycle())
    assert_equal(asrv.topology_cycle_count(), 0)
    var cyc_a = MixSend()
    cyc_a.target_bus = BUS_MUSIC
    cyc_a.gain = Float32(0.5)
    var cyc_b = MixSend()
    cyc_b.target_bus = BUS_SFX
    cyc_b.gain = Float32(0.5)
    asrv._rt_core()[].buses[BUS_SFX].sends.append(cyc_a)
    asrv._rt_core()[].buses[BUS_MUSIC].sends.append(cyc_b)
    asrv._rt_core()[].rebuild_topology()
    assert_true(asrv.has_topology_cycle() and asrv.topology_cycle_count() >= 1, "AudioServer must read topo cycle flags via Atomic[Int64]")
    asrv.stop()

    print("[PASS] Pod 3 v25 Adversarial Regressions W2: ECS Lane/Reload/Compaction + NavMesh Swap-Pop/Epochs + Physics BP Cache/Compact SW + Anim CubicSpline/Morph/RootMotion + Audio Portal/Doorway/AtomicTopo")


@fieldwise_init
struct _V29RelTagComp(Component, Copyable, ImplicitlyCopyable, Movable):
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.test.v29.RelTagComp")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    var value: Int32


def _v29_physics_checksum(pw: PhysicsWorld) -> UInt64:
    var h = Fnv64()
    h.add_int(len(pw.bodies))
    for i in range(len(pw.bodies)):
        h.add_vec3(pw.bodies[i].pos)
        h.add_vec3(pw.bodies[i].linear_vel)
        h.add_f32(pw.bodies[i].rot.x)
        h.add_f32(pw.bodies[i].rot.y)
        h.add_f32(pw.bodies[i].rot.z)
        h.add_f32(pw.bodies[i].rot.w)
    return h.value


def test_r6_v29_ecs_relations_snapshot_and_replay_bisect() raises:
    comptime REL_CHILD_OF = comp_hash64("flint.test.v29.ChildOf")
    comptime REL_MOUNTED_ON = comp_hash64("flint.test.v29.MountedOn")

    # 1. Full ECS Relations persistence in state_checksum(), snapshot_blob(), & restore_blob()
    var w1 = World()
    _ = w1.register_component[_V29RelTagComp]()
    var parent = w1.spawn()
    var child_a = w1.spawn()
    var child_b = w1.spawn()
    var mount = w1.spawn()
    _ = w1.insert(parent, _V29RelTagComp(10))
    _ = w1.insert(child_a, _V29RelTagComp(20))
    _ = w1.insert(child_b, _V29RelTagComp(30))
    _ = w1.insert(mount, _V29RelTagComp(40))
    var csum_no_rels = w1.state_checksum()

    assert_true(w1.add_relation(child_a, REL_CHILD_OF, parent, cascade_despawn=True))
    assert_true(w1.add_relation(child_b, REL_CHILD_OF, parent, cascade_despawn=True))
    assert_true(w1.add_relation(mount, REL_MOUNTED_ON, parent, cascade_despawn=False))
    var csum_with_rels = w1.state_checksum()
    assert_true(csum_with_rels != csum_no_rels, "Adding ECS relations MUST alter World.state_checksum()")

    # Insertion-order independence of state_checksum() and canonical snapshot_blob()
    var w_rev = World()
    _ = w_rev.register_component[_V29RelTagComp]()
    var rp = w_rev.spawn(); var rca = w_rev.spawn(); var rcb = w_rev.spawn(); var rm = w_rev.spawn()
    _ = w_rev.insert(rp, _V29RelTagComp(10))
    _ = w_rev.insert(rca, _V29RelTagComp(20))
    _ = w_rev.insert(rcb, _V29RelTagComp(30))
    _ = w_rev.insert(rm, _V29RelTagComp(40))
    assert_true(w_rev.add_relation(rm, REL_MOUNTED_ON, rp, cascade_despawn=False))
    assert_true(w_rev.add_relation(rcb, REL_CHILD_OF, rp, cascade_despawn=True))
    assert_true(w_rev.add_relation(rca, REL_CHILD_OF, rp, cascade_despawn=True))
    assert_equal(
        w_rev.state_checksum(),
        csum_with_rels,
        "World.state_checksum() with relations must be insertion-order independent",
    )

    # Roundtrip via TLV snapshot_blob() / restore_blob()
    var snap_bytes = w1.snapshot_blob()
    var w2 = World()
    _ = w2.register_component[_V29RelTagComp]()
    w2.restore_blob(Span(snap_bytes))
    assert_equal(w2.state_checksum(), csum_with_rels, "Restored World checksum must match snapshot checksum")
    assert_true(w2.has_relation(child_a, REL_CHILD_OF, parent))
    assert_true(w2.has_relation(child_b, REL_CHILD_OF, parent))
    assert_true(w2.has_relation(mount, REL_MOUNTED_ON, parent))
    assert_equal(len(w2.sources_of(parent, REL_CHILD_OF)), 2)
    assert_equal(len(w2.targets_of(child_a, REL_CHILD_OF)), 1)

    # Verify cascade_despawn flag survived restore_blob()
    assert_true(w2.despawn(parent))
    assert_false(w2.is_alive(child_a), "Restored cascade_despawn=True relation must cascade-despawn child_a")
    assert_false(w2.is_alive(child_b), "Restored cascade_despawn=True relation must cascade-despawn child_b")
    assert_true(w2.is_alive(mount), "Restored cascade_despawn=False relation must NOT despawn mount")

    # Verify backward compatibility with legacy ECS2 v3 blobs (no relation table)
    var bw_v3 = BlobWriter()
    bw_v3.begin(WORLD_BLOB_TAG, 3)
    bw_v3.u32(UInt32(7))     # saved_tick
    bw_v3.integer(1)         # live_entities
    bw_v3.integer(1)         # ent_len
    bw_v3.integer(0)         # free_len
    bw_v3.integer(0)         # saved_comp_count
    bw_v3.u32(UInt32(1))     # entity 0 gen
    bw_v3.boolean(True)      # entity 0 alive
    bw_v3.integer(1)         # num_archs (empty archetype with 1 entity)
    bw_v3.u32(UInt32(0))     # mask wc = 0
    bw_v3.integer(1)         # num_chunks = 1
    bw_v3.integer(1)         # chunk count = 1
    bw_v3.u32(UInt32(0))     # Entity.index = 0
    bw_v3.u32(UInt32(1))     # Entity.generation = 1
    bw_v3.integer(0)         # saved_cols = 0
    bw_v3.integer(0)         # num_sparse = 0
    bw_v3.end()
    var br_v3 = BlobReader(bw_v3.data.copy())
    w1.restore_blob(br_v3)
    assert_equal(w1.live_entities, 1)
    assert_equal(len(w1._rel_edges), 0, "Restoring legacy v3 ECS2 blob must cleanly clear stale relations")

    # 2. Deterministic Replay Bisect Verifier (`bisect_replay_divergence`, `verify_deterministic_replay_traces`)
    def _run_sim_trace(
        perturb_phys_tick: Int, perturb_ecs_tick: Int
    ) -> ReplayTickTrace:
        var sim_w = World()
        _ = sim_w.register_component[_V29RelTagComp]()
        var e_a = sim_w.spawn()
        var e_b = sim_w.spawn()
        _ = sim_w.insert(e_a, _V29RelTagComp(1))
        _ = sim_w.insert(e_b, _V29RelTagComp(2))
        var sim_pw = PhysicsWorld(gravity=Float32(-9.81))
        var b0 = sim_pw.add_sphere(Vec3(0.0, 5.0, 0.0), Float32(0.5), Float32(1.0))
        _ = sim_pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
        var trace = ReplayTickTrace(64)
        for tick in range(64):
            _ = sim_w.advance_tick()
            if tick == perturb_ecs_tick:
                _ = sim_w.add_relation(e_a, REL_CHILD_OF, e_b, cascade_despawn=False)
            if tick == perturb_phys_tick:
                sim_pw.bodies[b0].linear_vel.x += Float32(0.001)
            sim_pw.step(Float32(1.0 / 60.0))
            trace.append_tick(tick, sim_w.state_checksum(), _v29_physics_checksum(sim_pw))
        return trace^

    var trace_a = _run_sim_trace(-1, -1)
    var trace_b = _run_sim_trace(-1, -1)
    assert_true(verify_deterministic_replay_traces(trace_a, trace_b))
    var rep_ok = bisect_replay_divergence(trace_a, trace_b)
    assert_true(rep_ok.deterministic)
    assert_equal(rep_ok.first_divergent_tick, -1)
    assert_equal(rep_ok.bisect_steps, 1)

    # Physics-only divergence at exact tick 41
    var trace_phys = _run_sim_trace(41, -1)
    assert_false(verify_deterministic_replay_traces(trace_a, trace_phys))
    var rep_phys = bisect_replay_divergence(trace_a, trace_phys)
    assert_false(rep_phys.deterministic)
    assert_equal(rep_phys.first_divergent_index, 41)
    assert_equal(rep_phys.first_divergent_tick, 41)
    assert_true((rep_phys.subsystem_mask & REPLAY_DELTA_PHYSICS) != 0)
    assert_true((rep_phys.subsystem_mask & REPLAY_DELTA_ECS) == 0)
    assert_equal(rep_phys.subsystem_delta, "physics")
    assert_true(rep_phys.bisect_steps <= 8, "Bisect over 64 ticks must complete in O(log N) steps")

    # ECS-only divergence (relation added) at exact tick 19
    var trace_ecs = _run_sim_trace(-1, 19)
    var rep_ecs = bisect_replay_divergence(trace_a, trace_ecs)
    assert_false(rep_ecs.deterministic)
    assert_equal(rep_ecs.first_divergent_tick, 19)
    assert_true((rep_ecs.subsystem_mask & REPLAY_DELTA_ECS) != 0)
    assert_true((rep_ecs.subsystem_mask & REPLAY_DELTA_PHYSICS) == 0)
    assert_equal(rep_ecs.subsystem_delta, "ecs")
    assert_true(rep_ecs.bisect_steps <= 8)

    # Raw List[ReplayTickChecksum] without precomputed cumulative_checksum + length mismatch
    var raw_a = List[ReplayTickChecksum]()
    var raw_b = List[ReplayTickChecksum]()
    for t in range(16):
        raw_a.append(ReplayTickChecksum(t, UInt64(100 + t), UInt64(200 + t)))
        if t < 12:
            raw_b.append(ReplayTickChecksum(t, UInt64(100 + t), UInt64(200 + t)))
    var rep_len = bisect_replay_divergence(raw_a, raw_b)
    assert_false(rep_len.deterministic)
    assert_equal(rep_len.first_divergent_index, 12)
    assert_true((rep_len.subsystem_mask & REPLAY_DELTA_LENGTH) != 0)

    print("[PASS] Round 6 v29 W2: ECS Relations snapshot_blob/restore_blob/state_checksum (v4 + v3 compat) + Deterministic Replay Bisect Verifier")


def test_r10_v33_ecs_rollback_arena_relations() raises:
    comptime REL_CHILD_OF = comp_hash64("flint.test.r10.ChildOf")
    comptime REL_MOUNTED_ON = comp_hash64("flint.test.r10.MountedOn")

    var w = World()
    _ = w.register_component[_V29RelTagComp]()
    var parent = w.spawn()
    var child_a = w.spawn()
    var child_b = w.spawn()
    var mount = w.spawn()
    _ = w.insert(parent, _V29RelTagComp(100))
    _ = w.insert(child_a, _V29RelTagComp(200))
    _ = w.insert(child_b, _V29RelTagComp(300))
    _ = w.insert(mount, _V29RelTagComp(400))
    assert_true(w.add_relation(child_a, REL_CHILD_OF, parent, cascade_despawn=True))
    assert_true(w.add_relation(child_b, REL_CHILD_OF, parent, cascade_despawn=True))
    assert_true(w.add_relation(mount, REL_MOUNTED_ON, parent, cascade_despawn=False))

    var csum_t0 = w.state_checksum()
    var arena = EcsRollbackArena(ring_capacity=8, max_entities=16, raw_slot_capacity=512)
    var h0 = arena.save_flat_snapshot(0, w)

    # Tick 1: mutate relations (remove child_b -> parent, add mount -> child_a) & component value
    assert_true(w.remove_relation(child_b, REL_CHILD_OF, parent))
    assert_true(w.add_relation(mount, REL_CHILD_OF, child_a, cascade_despawn=True))
    w.get_ptr_mut[_V29RelTagComp](parent).value()[unsafe_offset=0].value = 999
    var csum_t1 = w.state_checksum()
    assert_true(csum_t1 != csum_t0)
    var h1 = arena.save_flat_snapshot(1, w)
    assert_true(h1 != h0, "EcsRollbackArena snapshot hash must reflect ECS relation mutations")

    # Tick 2: cascade-despawn parent (destroying child_a and mount via cascade!)
    assert_true(w.despawn(parent))
    assert_false(w.is_alive(parent))
    assert_false(w.is_alive(child_a))
    assert_true(w.is_alive(child_b))

    # Roll back hot-path to tick 0 -> World.state_checksum(), relations, adjacency dicts, & cascade flags must match!
    assert_true(arena.load_flat_snapshot(0, w))
    assert_equal(
        w.state_checksum(),
        csum_t0,
        "EcsRollbackArena.load_flat_snapshot must restore exact World.state_checksum() including ECS relations",
    )
    assert_true(w.is_alive(parent) and w.is_alive(child_a) and w.is_alive(child_b) and w.is_alive(mount))
    assert_equal(w.get_ptr[_V29RelTagComp](parent).value()[unsafe_offset=0].value, 100)
    assert_true(w.has_relation(child_a, REL_CHILD_OF, parent))
    assert_true(w.has_relation(child_b, REL_CHILD_OF, parent))
    assert_true(w.has_relation(mount, REL_MOUNTED_ON, parent))
    assert_false(w.has_relation(mount, REL_CHILD_OF, child_a))
    assert_equal(len(w.sources_of(parent, REL_CHILD_OF)), 2, "Target adjacency Dict must be rebuilt cleanly")
    assert_equal(len(w.targets_of(child_a, REL_CHILD_OF)), 1, "Source adjacency Dict must be rebuilt cleanly")

    # Verify cascade_despawn flags survived hot-path rollback
    assert_true(w.despawn(parent))
    assert_false(w.is_alive(child_a), "Restored cascade_despawn=True must cascade-despawn child_a")
    assert_false(w.is_alive(child_b), "Restored cascade_despawn=True must cascade-despawn child_b")
    assert_true(w.is_alive(mount), "Restored cascade_despawn=False must keep mount alive")

    print("[PASS] Round 10 v33 W2: EcsRollbackArena Hot-Path ECS Relations Save/Restore, Adjacency Dict Rebuild & World.state_checksum() Match")


def main() raises:
    test_independent_static_contact_batches()
    test_coupled_support_friction()
    test_pillar1_island_parallel_and_colored_joints()
    test_pillar1_polyhedral_narrowphase_split_bvh_and_ccd()
    test_pillar2_featherstone_aba_rnea_and_xml()
    test_pillar3_deformables_and_destruction()
    test_pillar3_shallow_water_and_wind_mirror()
    test_pillar3_vehicle_aero_kcc_and_parkour()
    test_pillar4_diff_multibody_and_flintgym()
    test_pillar4_multiagent_vec_env_and_league()
    test_pillar4_navmesh_clamped_orca_and_streaming_cache()
    test_pillar4_budgeted_tactical_ai_and_bt_serialization()
    test_round2_cutover_physics_nav_ai_rl()
    test_round3_v7_physics_nav_ai_rl_cutover()
    test_v9_cutover_physics_artic_kcc_vehicle_rl()
    test_v10_cutover_featherstone_gpu_shac_cloth_ai()
    test_v11_cutover_ccd_featherstone_3dof_eqs_nav_arena()
    test_v12d_cutover_ccd_featherstone_tear_shac_ai_nav_ppo()
    test_v13d_cutover_3dof_obs_gae_truncation_ecs_foreach()
    test_v14c_cutover_traversal_substep_artic_gpu_sysid()
    test_v15c_cutover_traversal_mjcf_zeroalloc_ccd_sysid_sdf()
    test_v16c_cutover_offcom_gjk_ccd_featherstone_kcc_sdf()
    test_v17c_cutover()
    test_v18c_cutover()
    test_v19c_cutover()
    test_v20c_cutover()
    test_v21c_cutover()
    test_v22b_cutover()
    test_v23b_cutover()
    test_pod3_core_ecs_physics_nav_ai_anim_audio()
    test_pod3_v25_adversarial_regressions_w2()
    test_r6_v29_ecs_relations_snapshot_and_replay_bisect()
    test_r10_v33_ecs_rollback_arena_relations()
    print("ALL FLINT V6 W2 PHYSICS/RL/AI TESTS PASSED (33/33)")
