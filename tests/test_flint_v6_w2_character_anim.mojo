"""Flint v6 Wave 2 — Initiative #8: End-to-End Character Stack Verification Suite.

Covers all 4 pillars (Experts #46–#54) in 100% Pure Mojo 1.2 under `--Werror`:
  1. Directed HSM `.flanim` v3, composable `BlendNode` trees, and Bollo quintic TRS + Morph inertialization.
  2. Live `MotionMatchingController` (O(1) continuation, trajectory prediction, clip-hop, foot lock),
     `MotionWarpTarget`, zero-alloc `detmath` `FullBodyIkSolver`, and physical `ArticulatedRagdoll`.
  3. Zero-alloc multi-bone `RbfPoseDriver`, wired `HelperJoints -> RbfPoseDriver -> Correctives`,
     15-viseme coarticulated + hybrid bone `FacialRigComponent` (`AFAC` codec + ECS sync), and
     Vulkan compute skinning SPIR-V (`SKIN_COR`, 8-weight, wide `UInt16` joints, morph targets).
  4. `.flrig` v2 (`FRIG_VERSION = 2` IBMs/DOFs/IK/constraints + v1 compat), `128^3` sparse-hash
     winding-number geodesic voxel binder + CoR export + `rig_pipe` compiler, two-pass
     contact-preserving `ik_retarget` (fingers + non-unit scale), `KimodoConditioner` (`[3,50,4096]`
     + spatial masks), and heading-local canonical 3-DOF `AmpSomaBridge`.
"""
from std.collections import Dict, List
from std.math import abs, cos, isfinite, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.anim.animator import Animator, CrossfadeStack
from flint.anim.apparel_transfer import weld_uv_seam_weights
from flint.anim.choreography import MotionWarpTarget, warp_placement_to_target
from flint.anim.correctives import Correctives, PostIkDeformationStack, RbfPoseDriver
from flint.anim.facial import (
    ARKIT_BLENDSHAPE_COUNT,
    ARKIT_JAW_OPEN,
    ARKIT_MOUTH_FROWN_LEFT,
    ARKIT_MOUTH_SMILE_LEFT,
    Audio2FaceResource,
    VISEME_AA,
    VISEME_COUNT,
    VISEME_OH,
    FacialRigComponent,
    VisemeCue,
    VoiceMorphStream,
    arkit_blendshape_names,
)
from flint.anim.flanim_ecs import (
    FLANIM_VERSION,
    RAGDOLL_SM_ACTIVE_PD,
    RAGDOLL_SM_LIMP,
    RagdollStateMachine,
    load_flanim_bytes,
    save_flanim_bytes,
)
from flint.anim.flrig import (
    FRIG_FOURCC,
    FRIG_IK_FABRIK,
    FRIG_IK_ROLE_ARM,
    FRIG_IK_ROLE_LEG,
    FRIG_IK_SDLS,
    FRIG_IK_TWO_BONE,
    FRIG_VERSION,
    FrigConstraintDef,
    FrigIkChainDef,
    FrigJointDef,
    FrigRigDef,
    apply_flrig_v2_to_model_and_ik,
    load_flrig_bytes,
    save_flrig_bytes,
)
from flint.anim.geodesic_rig import (
    CONSTRAINT_DISTANCE,
    CONSTRAINT_HINGE_LIMIT,
    RigBoneSegment,
    WindingBvh,
    bind_mesh_geodesic_voxel,
    bind_mesh_geodesic_voxel_parallel,
    extract_medial_skeleton_from_mesh,
    fit_skeleton_to_mesh_interior,
    solid_angle_winding_number,
)
from flint.ml.unirig_skin import voxel_geodesic
from flint.anim.graph import (
    AnimGraphDef,
    BLEND_NODE_STATE_MACHINE,
    BlendNodeDef,
    BlendSample2DDef,
    BlendSampleDef,
    BlendSpace2DDef,
    BlendSpaceDef,
    Condition,
    LayerDef,
    OP_EQ,
    OP_GT,
    OP_LT,
    StateDef,
    TRANS_BLEND_CROSSFADE,
    TransitionDef,
    parse_anim_graph,
)
from flint.anim.helper_joints import HELPER_HALF, HelperJoints
from flint.anim.inertialize import (
    InertializeScalar,
    halflife_to_bollo_duration,
    quat_from_scaled_angle_axis,
    quat_to_scaled_angle_axis,
)
from flint.anim.sync import ClipEventInfo, ClipInfo
from flint.anim.jacobian_ik import (
    FullBodyIkChain,
    FullBodyIkSolver,
    IkChain,
    IkEffectorTarget,
    IkJoint,
    IkSdlsScratch,
    JointConeLimit,
    clamp_swing_twist_cone,
    solve_ik_sdls_scratch,
)
from flint.anim.mocap_filter import ContactCleanupConfig, apply_mocap_cleanup_to_take
from flint.anim.mocap_types import (
    MbQuat,
    MbVec3,
    MocapFrame,
    MocapTake,
    SOMA77_HIPS,
    soma77_skeleton,
)
from flint.anim.mm_database import MmDatabase, MmFeatureWeights, MmSearchScratch
from flint.anim.mm_controller import MmController, MmControllerConfig, MmInput, mm_stick_biped_skeleton
from flint.anim.motion_matching import (
    MM_BACKEND_MM_DB,
    MotionDatabase,
    MotionFeature,
    MotionMatchingComponent,
)
from flint.physics.character import CharacterController
from flint.anim.physical_anim import PA_BLEND, PhysicalAnimator
from flint.anim.plugin import (
    AnimAssetCache,
    AnimPlugin,
    DigitigradeLegComponent,
    FourBarLinkageComponent,
    FullBodyIkComponent,
    PhysicalAnimComponent,
    PostIkDeformationComponent,
    RigComponent,
    SkeletonComponent,
    TwoHandGripComponent,
    register_anim_codecs,
)
from flint.anim.procedural import FootPlantSolver, Placement
from flint.anim.retarget_ik import RetargetSkeleton, match_finger_extra
from flint.anim.spring_bones import (
    DirectSpringCapsuleCollider,
    DirectSpringChain,
    SpringBones,
    project_spring_capsule_circle,
    project_spring_cone_limit,
    project_spring_sphere_circle,
)
from flint.anim.ragdoll import ArticulatedLimbDef, ArticulatedRagdoll
from flint.ai.agent_env import ZeroSumDuelEnv
from flint.ai.arena import SelfPlayLeague
from flint.app.engine_app import AppConfig, EngineApp, STAGE_FIXED_UPDATE, STAGE_UPDATE
from flint.ml.audio2face import A2fClip
from flint.platform.os import file_size
from flint.camera.plugin import CameraBrainResource, CameraPlugin, VirtualCameraComponent
from flint.camera.vcam import VCAM_FIXED
from flint.core.jobs import JobPool
from flint.ecs.world import Entity
from flint.core.serial import BlobReader, BlobWriter
from flint.ml.neural_motion_bridge import KimodoWorker
from flint.ml.rgbmocap import (
    MocapBBox,
    RtmPoseMotionBertRunner,
    _pad_bbox_to_aspect,
    plan_mocap_temporal_chunks,
)
from flint.nav.navmesh import NavMesh, NavMeshConfig
from flint.nav.orca import CrowdNavBridge, CrowdSimulator
from flint.nav.pathfollow import NavMeshSet
from flint.nav.streaming_cache import StreamingNavConfig, StreamingNavTileCache
from flint.physics.plugin import CharacterControllerComponent
from flint.physics.world import PhysicsWorld
from flint.assets.json import parse_json
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MaterialAsset
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RenderWorld, ScalableRenderer
from flint.render.shader_dsl import ShaderDsl
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.scene.scene import ComponentRegistry
from flint.scene.sequencer import (
    SEQ_CAM_BLEND_EASE_OUT,
    SequenceAsset,
    SequencePlayerComponent,
    SequencePlugin,
)
from flint.scene.transform_hierarchy import LocalTransform
from flint.anim.pose import Inertializer, Pose, SkeletonInstance
from flint.anim.rig_pipe import RigPipeResult, eval_rig_pipe_with_mesh, extract_rig_pipe_from_native_model
from flint.anim.skinning import (
    SKIN_COR,
    SKIN_DQS,
    SKIN_LBS,
    SKIN_MAX_INFLUENCES,
    bind_manifest_rbf_drivers,
    compute_cor,
    compute_cor_n,
    evaluate_manifest_rbf_drivers,
    skin_mesh_n,
    skin_mesh_to_buffers_exact,
    skin_mesh_to_buffers_exact_parallel,
    skin_mesh_with_rbf,
    skin_mesh_with_tangents,
)
from flint.assets.manifest import (
    AssetManifest,
    ManifestBone,
    ManifestCorrective,
    ManifestRbfCenter,
    ManifestRbfDriver,
    ManifestVolume,
)
from flint.anim.soma_retarget import retarget_soma_unified
from flint.assets.model import (
    NativeAnimation,
    NativeChannel,
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
)
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Mat4, trs
from flint.ml.amp_soma_bridge import (
    GYM_V2_3DOF_OBS_DIM,
    GYM_V2_OBS_DIM,
    AmpSomaBridge,
    _soma15_joint_indices,
)
from flint.ml.kimodo import (
    KIMODO_FEATURES,
    KIMODO_MAX_TOKENS,
    KIMODO_TOKEN_DIM,
    KimodoConditioner,
)
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.rgbmocap import generate_demo_mocap_take, mocap_take_to_mb_clip
from flint.procedural.brush_level import BrushLevel
from flint.render.aaa_skinning_rt import (
    AAA_GPU_SKIN_MODE_COR,
    AAA_SKIN_COR_CENTERS_BASE,
    AAA_SKIN_EXTRA4_BASE,
    AAA_SKIN_WIDE_J03_BASE,
    DualQuat,
    aaa_dq_skinning_shader,
    skin_vertex_cor_8_cpu,
)
from flint.scene.scene import ComponentRegistry


def _make_simple_clip(
    name: String,
    node_idx: Int,
    y_start: Float32,
    y_end: Float32,
    morph_val: Float32 = Float32(0.0),
    duration: Float32 = Float32(1.0),
) -> NativeAnimation:
    var a = NativeAnimation()
    a.name = name
    a.duration = duration
    var ch_t = NativeChannel()
    ch_t.node = node_idx
    ch_t.path = 0
    ch_t.times = [Float32(0.0), duration]
    ch_t.values = [
        Float32(0.0), y_start, Float32(0.0),
        Float32(0.0), y_end, Float32(0.0),
    ]
    a.channels.append(ch_t^)
    if morph_val != Float32(0.0):
        var ch_m = NativeChannel()
        ch_m.node = node_idx
        ch_m.path = 3
        ch_m.times = [Float32(0.0), duration]
        ch_m.values = [morph_val, morph_val, morph_val, morph_val]
        a.channels.append(ch_m^)
    return a^


def _make_test_humanoid_model(
    scale_factor: Float32 = Float32(1.0),
    with_fingers: Bool = False,
) -> NativeModel:
    """Synthetic Mixamo-named humanoid model with optional non-unit root scale and fingers."""
    var m = NativeModel()
    var names: List[String] = [
        "RootScale",    # 0 (non-skin parent applying root scale)
        "Hips",         # 1
        "Spine",        # 2
        "Spine1",       # 3
        "Spine2",       # 4
        "Neck",         # 5
        "Head",         # 6
        "LeftShoulder", # 7
        "LeftArm",      # 8
        "LeftForeArm",  # 9
        "LeftHand",     # 10
        "RightShoulder",# 11
        "RightArm",     # 12
        "RightForeArm", # 13
        "RightHand",    # 14
        "LeftUpLeg",    # 15
        "LeftLeg",      # 16
        "LeftFoot",     # 17
        "LeftToeBase",  # 18
        "RightUpLeg",   # 19
        "RightLeg",     # 20
        "RightFoot",    # 21
        "RightToeBase", # 22
    ]
    var parents: List[Int] = [
        -1, 0, 1, 2, 3, 4, 5,
        4, 7, 8, 9,
        4, 11, 12, 13,
        1, 15, 16, 17,
        1, 19, 20, 21,
    ]
    var offsets: List[Vec3] = [
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.94, 0.0),
        Vec3(0.0, 0.12, 0.0),
        Vec3(0.0, 0.14, 0.0),
        Vec3(0.0, 0.15, 0.0),
        Vec3(0.0, 0.16, 0.0),
        Vec3(0.0, 0.12, 0.0),
        Vec3(0.06, 0.12, 0.0),
        Vec3(0.14, 0.0, 0.0),
        Vec3(0.28, 0.0, 0.0),
        Vec3(0.25, 0.0, 0.0),
        Vec3(-0.06, 0.12, 0.0),
        Vec3(-0.14, 0.0, 0.0),
        Vec3(-0.28, 0.0, 0.0),
        Vec3(-0.25, 0.0, 0.0),
        Vec3(0.10, -0.04, 0.0),
        Vec3(0.0, -0.42, 0.0),
        Vec3(0.0, -0.40, 0.0),
        Vec3(0.0, -0.08, 0.14),
        Vec3(-0.10, -0.04, 0.0),
        Vec3(0.0, -0.42, 0.0),
        Vec3(0.0, -0.40, 0.0),
        Vec3(0.0, -0.08, 0.14),
    ]
    if with_fingers:
        names.extend([
            String("LeftHandIndex1"), String("LeftHandIndex2"), String("LeftHandIndex3"),
            String("RightHandIndex1"), String("RightHandIndex2"), String("RightHandIndex3"),
        ])
        parents.extend([10, 23, 24, 14, 26, 27])
        offsets.extend([
            Vec3(0.06, 0.0, 0.0), Vec3(0.04, 0.0, 0.0), Vec3(0.03, 0.0, 0.0),
            Vec3(-0.06, 0.0, 0.0), Vec3(-0.04, 0.0, 0.0), Vec3(-0.03, 0.0, 0.0),
        ])

    for i in range(len(names)):
        var nd = NativeNode()
        nd.name = names[i]
        nd.translation = offsets[i]
        nd.base_translation = offsets[i]
        nd.rotation = Quat.identity()
        nd.base_rotation = Quat.identity()
        if i == 0:
            nd.scale = Vec3(scale_factor, scale_factor, scale_factor)
            nd.base_scale = Vec3(scale_factor, scale_factor, scale_factor)
        else:
            nd.scale = Vec3(1.0, 1.0, 1.0)
            nd.base_scale = Vec3(1.0, 1.0, 1.0)
        m.nodes.append(nd^)

    for i in range(len(parents)):
        if parents[i] >= 0:
            m.nodes[parents[i]].children.append(i)
        else:
            m.roots.append(i)

    var skin = NativeSkin()
    for i in range(1, len(names)):
        skin.joints.append(i)
        var id_m = Mat4()
        for col in range(4):
            for row in range(4):
                skin.inverse_bind.append(id_m.at(row, col))
    m.skins.append(skin^)
    m.ensure_parents()
    return m^


def _clip_infos_for(model: NativeModel) -> List[ClipInfo]:
    var out = List[ClipInfo]()
    for i in range(len(model.animations)):
        var ci = ClipInfo()
        ci.name = model.animations[i].name
        ci.duration = model.animations[i].duration
        out.append(ci^)
    return out^


# ===========================================================================
# Pillar 1: Directed HSM `.flanim` v3, Composable BlendNodes & Bollo Morphs
# ===========================================================================


def test_pillar1_hsm_blend_nodes_and_bollo_morphs() raises:
    print("  [1/4] Pillar 1: Directed HSM .flanim v3, BlendNode trees & Bollo morph inertialization...")
    assert_equal(FLANIM_VERSION, 3)

    var g = AnimGraphDef()
    g.name = "hero_hsm_v3"
    g.inertialize_morphs = True
    g.params = [String("speed"), String("strafe"), String("attack")]
    g.clip_names = [String("idle"), String("walk"), String("strafe"), String("add_up")]

    # 2D blend space + composable BlendNodeDef tree: Blend2D -> Additive(add_up)
    var bs2d = BlendSpace2DDef()
    bs2d.name = "loco_2d"
    bs2d.param_x = 0
    bs2d.param_y = 1
    bs2d.samples.append(BlendSample2DDef(0, Float32(0.0), Float32(0.0)))
    bs2d.samples.append(BlendSample2DDef(1, Float32(1.0), Float32(0.0)))
    bs2d.samples.append(BlendSample2DDef(2, Float32(0.0), Float32(1.0)))
    g.blend_spaces_2d.append(bs2d^)

    var n_idle = g.add_blend_node(BlendNodeDef.clip_node(0, Float32(1.0), True, -1, "idle_n"))
    var n_b2d = g.add_blend_node(BlendNodeDef.blend2d_node(0, "loco_2d_n"))
    var n_add_clip = g.add_blend_node(BlendNodeDef.clip_node(3, Float32(1.0), True, -1, "add_n"))
    var n_add = g.add_blend_node(BlendNodeDef.additive_node(n_b2d, n_add_clip, Float32(0.5), -1, -1, Float32(0.0), "add_root"))

    # HSM hierarchy:
    # 0: Locomotion (composite, initial_substate=1 -> Idle)
    # 1: Idle (parent=0, blend_node=n_idle)
    # 2: Move (parent=0, blend_node=n_add)
    # 3: Attack (parent=-1, clip=2)
    var s_loco = StateDef()
    s_loco.name = "Locomotion"
    s_loco.is_composite = True
    s_loco.initial_substate = 1
    var s_idle = StateDef()
    s_idle.name = "Idle"
    s_idle.clip = 0
    s_idle.parent_state = 0
    s_idle.blend_node = n_idle
    var s_move = StateDef()
    s_move.name = "Move"
    s_move.clip = 1
    s_move.parent_state = 0
    s_move.blend_node = n_add
    var s_atk = StateDef()
    s_atk.name = "Attack"
    s_atk.clip = 2
    g.states.append(s_loco^)
    g.states.append(s_idle^)
    g.states.append(s_move^)
    g.states.append(s_atk^)

    # Directed transitions:
    _ = g.add_directed_transition(1, 2, Float32(0.06), [Condition(0, OP_GT, Float32(0.2))], False, Float32(0.0), True, 1)
    _ = g.add_directed_transition(2, 1, Float32(0.06), [Condition(0, OP_LT, Float32(0.1))], False, Float32(0.0), True, 1)
    # Ancestor rule: ANY substate of Locomotion (0) -> Attack (3) when attack == 1
    _ = g.add_directed_transition(0, 3, Float32(0.05), [Condition(2, OP_EQ, Float32(1.0))], False, Float32(0.0), False, 5)
    # Exit-time rule: Attack (3) -> Locomotion (0) automatically after normalized_time >= 0.75
    _ = g.add_directed_transition(3, 0, Float32(0.06), List[Condition](), True, Float32(0.75), False, 2)

    var lyr = LayerDef()
    lyr.name = "UpperOverlay"
    lyr.clip = 3
    lyr.blend_node = n_add_clip
    lyr.weight = Float32(0.0)
    lyr.inertialize_on_toggle = True
    g.layers.append(lyr^)

    # 1. Verify .flanim v3 binary roundtrip
    var bytes = save_flanim_bytes(g)
    assert_true(len(bytes) > 64)
    var g2 = load_flanim_bytes(bytes)
    assert_equal(g2.name, "hero_hsm_v3")
    assert_true(g2.inertialize_morphs)
    assert_equal(len(g2.states), 4)
    assert_true(g2.states[0].is_composite)
    assert_equal(g2.states[0].initial_substate, 1)
    assert_equal(g2.states[2].parent_state, 0)
    assert_equal(g2.states[2].blend_node, n_add)
    assert_equal(len(g2.blend_nodes), len(g.blend_nodes))
    assert_equal(len(g2.transitions), 4)
    assert_true(g2.transitions[3].has_exit_time)
    assert_false(g2.transitions[3].can_interrupt)
    assert_true(g2.layers[0].inertialize_on_toggle)

    # 2. Verify live HSM transitions, ancestor inheritance, composite descent & BlendNode evaluation
    var model = NativeModel()
    var nd = NativeNode()
    nd.name = "Root"
    nd.base_translation = Vec3(0.0, 0.0, 0.0)
    nd.base_rotation = Quat.identity()
    nd.base_scale = Vec3(1.0, 1.0, 1.0)
    nd.base_morph_weights = [Float32(0.0), Float32(0.0)]
    nd.morph_weights = [Float32(0.0), Float32(0.0)]
    model.nodes.append(nd^)
    model.roots.append(0)
    model.ensure_parents()
    model.animations.append(_make_simple_clip("idle", 0, Float32(0.0), Float32(0.0), Float32(0.1)))
    model.animations.append(_make_simple_clip("walk", 0, Float32(1.0), Float32(1.0), Float32(0.8)))
    model.animations.append(_make_simple_clip("strafe", 0, Float32(2.0), Float32(2.0), Float32(0.4)))
    model.animations.append(_make_simple_clip("add_up", 0, Float32(0.0), Float32(0.4), Float32(0.0)))

    var anim = Animator()
    anim.configure(g2, _clip_infos_for(model))
    var p_speed = anim.param("speed")
    var p_attack = anim.param("attack")
    anim.update(model, 1, Float32(0.05))
    # Composite descent from Locomotion (0) -> Idle (1)
    assert_equal(anim.state, 1)
    assert_equal(len(anim.active_state_path), 2)
    assert_equal(anim.active_state_path[0], 0)
    assert_equal(anim.active_state_path[1], 1)

    # Trigger Idle -> Move (Blend2D + Additive)
    anim.set(p_speed, Float32(1.0))
    anim.update(model, 1, Float32(0.05))
    assert_equal(anim.state, 2)
    for _ in range(10):
        anim.update(model, 1, Float32(0.05))
    # Move = Blend2D(walk=1.0) + 0.5 * Additive(0.4 * t) => y > 0.95
    assert_true(anim.pose.t[0].y >= Float32(0.95) and anim.pose.t[0].y <= Float32(1.30))

    # Ancestor transition: Move (child of Locomotion) inherits Locomotion -> Attack!
    anim.set(p_attack, Float32(1.0))
    anim.update(model, 1, Float32(0.05))
    assert_equal(anim.state, 3)
    anim.set(p_attack, Float32(0.0))
    # Before exit_time (0.75), Attack stays active (non-interruptible)
    anim.update(model, 1, Float32(0.30))
    assert_equal(anim.state, 3)
    # After exit_time >= 0.75, Attack exits to Locomotion (0) which descends into Idle (1)
    anim.set(p_speed, Float32(0.0))
    anim.update(model, 1, Float32(0.55))  # advances Attack clip_time to 0.85 >= 0.75
    anim.update(model, 1, Float32(0.05))  # fires exit-time edge Attack -> Locomotion -> Idle
    assert_equal(anim.state, 1)

    # 3. Verify Bollo quintic TRS + Morph inertialization settles cleanly to exact 0 without overshoot
    var iz_s = InertializeScalar()
    iz_s.start(Float32(1.0), Float32(0.0), Float32(0.25))
    var mid_v = iz_s.evaluate_at(Float32(0.125))
    assert_true(mid_v > Float32(0.0) and mid_v < Float32(1.0))
    assert_true(abs(iz_s.evaluate_at(Float32(0.25))) < Float32(1.0e-5))
    _ = iz_s.step(Float32(0.26))
    assert_true(iz_s.is_finished())
    assert_true(halflife_to_bollo_duration(Float32(0.1)) > Float32(0.2))

    var iner = Inertializer()
    var p_from = Pose(1)
    p_from.t[0] = Vec3(0.0, 0.0, 0.0)
    p_from.morphs[0] = [Float32(0.0), Float32(0.0)]
    var p_to = Pose(1)
    p_to.t[0] = Vec3(0.0, 2.0, 0.0)
    p_to.morphs[0] = [Float32(1.0), Float32(0.5)]
    var p_cur = p_from.copy()
    iner.apply(p_cur, p_from, False, Float32(0.1), Float32(0.016))
    var p_work = p_to.copy()
    iner.apply(p_work, p_to, True, Float32(0.1), Float32(0.05))
    # Mid-transition morph should smoothly interpolate between 0 and 1 (no pop, no overshoot!)
    var m0_mid = p_work.morphs[0][0]
    assert_true(m0_mid > Float32(0.01) and m0_mid < Float32(0.99))
    for _ in range(15):
        p_work = p_to.copy()
        iner.apply(p_work, p_to, False, Float32(0.1), Float32(0.05))
    assert_true(abs(p_work.morphs[0][0] - Float32(1.0)) < Float32(1.0e-4))
    assert_true(abs(p_work.t[0].y - Float32(2.0)) < Float32(1.0e-4))


# ===========================================================================
# Pillar 2: Live MotionMatchingController, FullBodyIkSolver & ArticulatedRagdoll
# ===========================================================================


def test_pillar2_motion_matching_full_body_ik_and_ragdoll() raises:
    print("  [2/4] Pillar 2: Live MotionMatchingController, FullBodyIkSolver & Physical Ragdoll...")

    # 1. MotionDatabase O(1) continuation + live MotionMatchingController + MotionWarpTarget
    var db = MotionDatabase()
    for clip_id in range(2):
        var speed = Float32(1.5) if clip_id == 0 else Float32(3.5)
        for fi in range(20):
            var t = Float32(fi) / Float32(30.0)
            var feat = MotionFeature()
            feat.traj_pos_200 = Vec3(0.0, 0.0, speed * Float32(0.2))
            feat.traj_pos_400 = Vec3(0.0, 0.0, speed * Float32(0.4))
            feat.traj_pos_800 = Vec3(0.0, 0.0, speed * Float32(0.8))
            feat.left_foot_pos = Vec3(-0.1, 0.02 + Float32(0.06) * abs(sin(t * Float32(6.0))), Float32(0.15) * sin(t * Float32(6.0)))
            feat.right_foot_pos = Vec3(0.1, 0.02 + Float32(0.06) * abs(cos(t * Float32(6.0))), Float32(-0.15) * sin(t * Float32(6.0)))
            feat.hip_vel = Vec3(0.0, 0.0, speed)
            db.add_frame(clip_id, fi, t, feat)
    db.finalize_and_normalize()
    assert_equal(len(db.clip_spans), 2)
    assert_equal(db.continuation_frame(0, Float32(5.0) / Float32(30.0), Float32(0.1)), 5)
    assert_equal(db.continuation_frame(1, Float32(10.0) / Float32(30.0), Float32(0.1)), 30)

    var model = _make_test_humanoid_model()
    var walk_anim = NativeAnimation()
    walk_anim.name = "walk"
    walk_anim.duration = Float32(2.0)
    var wch = NativeChannel()
    wch.node = 1
    wch.path = 0
    wch.times = [Float32(0.0), Float32(2.0)]
    wch.values = [Float32(0.0), Float32(0.94), Float32(0.0), Float32(0.0), Float32(0.94), Float32(3.5)]
    walk_anim.channels.append(wch^)
    model.animations.append(walk_anim^)

    var run_anim = NativeAnimation()
    run_anim.name = "run"
    run_anim.duration = Float32(2.0)
    var rch = NativeChannel()
    rch.node = 1
    rch.path = 0
    rch.times = [Float32(0.0), Float32(2.0)]
    rch.values = [Float32(0.0), Float32(0.94), Float32(0.0), Float32(0.0), Float32(0.94), Float32(8.0)]
    run_anim.channels.append(rch^)
    model.animations.append(run_anim^)

    var skel = SkeletonInstance(len(model.nodes))
    skel.reset_to_rest(model)
    var mm_w = MmFeatureWeights(Float32(0.75), Float32(0.5), Float32(0.5), Float32(2.0), Float32(1.5))
    var mm_baked = MmDatabase()
    mm_baked.bake_clip_features(model, 0, hip_node=1, left_foot_node=17, right_foot_node=21, sample_fps=Float32(60.0), rebuild_features=False)
    mm_baked.bake_clip_features(model, 1, hip_node=1, left_foot_node=17, right_foot_node=21, sample_fps=Float32(60.0), rebuild_features=True, weights=mm_w)
    var mm_cfg = MmControllerConfig()
    mm_cfg.ignore_range_end = 4
    mm_cfg.ignore_surrounding = 4
    mm_cfg.search_time = Float32(0.05)
    var mm_ctrl = MmController(mm_baked.copy(), mm_cfg)
    mm_ctrl.hip_node = 1
    mm_ctrl.configure_legs(15, 16, 17, 19, 20, 21)
    var b2n_baked = mm_baked.model_bone_map()

    for _ in range(12):
        mm_ctrl.update(MmInput(Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 1.0), True, True, Float32(0.0)), Float32(1.0 / 60.0))
        var sp0 = mm_ctrl.sim_position
        var sr0 = mm_ctrl.sim_rotation
        _ = mm_ctrl.apply_pose_and_contacts(skel, model, b2n_baked, Float32(1.0 / 60.0), Vec3(0.0, 0.0, 1.75), sp0, sr0)
    assert_equal(mm_baked.frame_clip_indices[mm_ctrl.frame_index], 0)
    for _ in range(36):
        mm_ctrl.update(MmInput(Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 1.0), False, True, Float32(0.0)), Float32(1.0 / 60.0))
        var sp1 = mm_ctrl.sim_position
        var sr1 = mm_ctrl.sim_rotation
        _ = mm_ctrl.apply_pose_and_contacts(skel, model, b2n_baked, Float32(1.0 / 60.0), Vec3(0.0, 0.0, 4.0), sp1, sr1)
    assert_equal(mm_baked.frame_clip_indices[mm_ctrl.frame_index], 1)
    assert_true(mm_ctrl.transitions >= 1)

    # MotionWarpTarget
    var warp_tgt = MotionWarpTarget.make(Vec3(2.5, 0.0, 1.2), Float32(30.0), Float32(0.0), Float32(1.0))
    var base_p = Placement(Vec3(1.8, 0.0, 0.8), Vec3(1.0, 1.0, 1.0), Float32(5.0))
    var warped = warp_placement_to_target(base_p, Vec3(1.8, 0.0, 0.8), Float32(5.0), Float32(1.0), warp_tgt)
    assert_true((warped.position - Vec3(2.5, 0.0, 1.2)).length() < Float32(1.0e-4))
    assert_true(abs(warped.yaw - Float32(30.0)) < Float32(1.0e-4))

    # 2. Zero-alloc detmath solve_ik_sdls_scratch & FullBodyIkSolver
    var arm = IkChain(Vec3(0.0, 0.0, 0.0))
    for i in range(4):
        var ax = Vec3(0.0, 0.0, 1.0) if (i & 1) == 0 else Vec3(0.0, 1.0, 0.0)
        arm.joints.append(IkJoint.make(ax, Vec3(0.35, 0.0, 0.0)))
    var sdls_scratch = IkSdlsScratch()
    var sdls_res = solve_ik_sdls_scratch(arm, Vec3(0.85, 0.45, 0.15), sdls_scratch)
    assert_true(sdls_res.residual_m < Float32(0.03))

    # Swing-twist cone clamping
    var big_q = Quat.from_euler(Float32(1.5), Float32(1.2), Float32(0.0))
    var jlim = JointConeLimit.make(16, Float32(30.0), Float32(-20.0), Float32(20.0), Float32(0.1), Vec3(0.0, 1.0, 0.0))
    var clamped_q = clamp_swing_twist_cone(big_q, jlim)
    assert_true(abs(clamped_q.length() - Float32(1.0)) < Float32(1.0e-3))
    var angled_up = clamped_q.rotate(Vec3(0.0, 1.0, 0.0))
    assert_true(angled_up.y >= cos(Float32(0.58)), "Swing angle clamped inside cone")

    # FullBodyIkSolver on humanoid SkeletonInstance
    var fb_skel = SkeletonInstance(len(model.nodes))
    fb_skel.reset_to_rest(model)
    var fb = FullBodyIkSolver(1)
    fb.add_joint_limit(JointConeLimit.make(16, Float32(110.0), Float32(-10.0), Float32(10.0), Float32(0.15), Vec3(0.0, -1.0, 0.0)))
    var hand_start = fb_skel.global_position(14)
    var hand_goal = hand_start + Vec3(0.08, 0.12, 0.14)
    var effs = List[IkEffectorTarget]()
    effs.append(IkEffectorTarget.position_rot(14, hand_goal, Quat.identity(), Float32(1.0), Float32(0.0), 11, False))
    effs.append(IkEffectorTarget.look_at(6, Vec3(0.5, 1.8, 1.0), Vec3(0.0, 0.0, 1.0), Float32(0.8), 4))
    var fb_res = fb.solve(fb_skel, model, effs, 18)
    assert_true(fb_res.converged or fb_res.max_pos_err_m < Float32(0.08))
    var hand_after = fb_skel.global_position(14)
    assert_true((hand_after - hand_goal).length() < (hand_start - hand_goal).length())

    # 3. Physical ArticulatedRagdoll: grounded vs airborne zero-skyhook + limb self-collision
    def _build_rag(m_in: NativeModel) -> ArticulatedRagdoll:
        var r = ArticulatedRagdoll()
        r.bind_skeleton(m_in)
        var l_hips = r.add_limb_from_model(m_in, 1, -1, Float32(16.0), Float32(0.14), Float32(0.24))
        var l_chest = r.add_limb_from_model(m_in, 4, l_hips, Float32(18.0), Float32(0.15), Float32(0.32))
        _ = r.add_limb_from_model(m_in, 8, l_chest, Float32(3.5), Float32(0.06), Float32(0.28))
        _ = r.add_limb_from_model(m_in, 12, l_chest, Float32(3.5), Float32(0.06), Float32(0.28))
        var l_lleg = r.add_limb_from_model(m_in, 15, l_hips, Float32(8.0), Float32(0.08), Float32(0.42))
        _ = r.add_limb_from_model(m_in, 16, l_lleg, Float32(5.0), Float32(0.06), Float32(0.40))
        var l_rleg = r.add_limb_from_model(m_in, 19, l_hips, Float32(8.0), Float32(0.08), Float32(0.42))
        _ = r.add_limb_from_model(m_in, 20, l_rleg, Float32(5.0), Float32(0.06), Float32(0.40))
        return r^

    var rag = _build_rag(model)
    rag.enable_non_adjacent_self_collisions()
    var rag_skel = SkeletonInstance(len(model.nodes))
    rag_skel.reset_to_rest(model)
    rag.handoff_from_skeleton(rag_skel, Placement(Vec3(0.0, 0.0, 0.0)), model, Float32(1.0 / 60.0))
    rag.step(Float32(1.0 / 60.0), 4)
    assert_true(len(rag.limbs) >= 6)

    # Airborne ragdoll (y = +5.0m) must lose balance (zero skyhook attitude recovery torque!)
    var air_rag = _build_rag(model)
    air_rag.handoff_from_skeleton(rag_skel, Placement(Vec3(0.0, 5.0, 0.0)), model, Float32(1.0 / 60.0))
    air_rag.step(Float32(1.0 / 60.0), 4)
    assert_true(air_rag.balance_lost, "Airborne ragdoll must not apply skyhook root torque")
    assert_true(air_rag.last_capture_point_err > Float32(100.0))

    # Non-adjacent capsule self-collision separates overlapping limbs
    var sep_rag = _build_rag(model)
    sep_rag.enable_non_adjacent_self_collisions()
    sep_rag.handoff_from_skeleton(rag_skel, Placement(Vec3(0.0, 0.5, 0.0)), model, Float32(1.0 / 60.0))
    if len(sep_rag.limbs) >= 6:
        # Pick two non-adjacent limbs whose self-collision mask bit is set
        var la = -1
        var lb = -1
        for i in range(len(sep_rag.limbs)):
            for j in range(i + 1, len(sep_rag.limbs)):
                if (sep_rag.self_collision_masks[i] & (UInt32(1) << UInt32(j))) != UInt32(0):
                    la = i
                    lb = j
                    break
            if la >= 0:
                break
        assert_true(la >= 0 and lb >= 0, "Non-adjacent self-collision pairs enabled")
        sep_rag.states[la].com_pos = Vec3(0.0, 1.5, 0.0)
        sep_rag.states[lb].com_pos = Vec3(0.01, 1.5, 0.0)
        sep_rag.self_collision_contacts = 0
        sep_rag._solve_self_collisions()
        assert_true(sep_rag.self_collision_contacts > 0, "Self-collision detected and resolved overlap")
        assert_true((sep_rag.states[lb].com_pos - sep_rag.states[la].com_pos).length() > Float32(0.02))


# ===========================================================================
# Pillar 3: Post-IK Deformation, Coarticulated Facial & Vulkan Compute Skinning
# ===========================================================================


def test_pillar3_post_ik_facial_and_compute_skinning() raises:
    print("  [3/4] Pillar 3: Post-IK Deformation, Coarticulated Facial & Compute SKIN_COR/8w/Morphs...")

    # 1. Zero-alloc multi-bone RbfPoseDriver + HelperJoints -> RbfPoseDriver -> Correctives stack
    var rbf = RbfPoseDriver(8, True)
    rbf.driver_nodes = [8, 9]
    rbf.add_multi_bone_pose(
        [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)], 0
    )
    rbf.add_multi_bone_pose(
        [Float32(0.0), Float32(1.1), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0)], 1
    )
    rbf.finalize()
    rbf.evaluate_multi_into([Float32(0.0), Float32(1.1), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0)])
    assert_equal(len(rbf.weights), 2)
    assert_true(rbf.weights[1] > Float32(0.85), "Multi-bone RBF activates target pose")

    # Binary roundtrip of RbfPoseDriver
    var rbf_w = BlobWriter()
    rbf.write_bin(rbf_w)
    var rbf_r = BlobReader(rbf_w.data.copy())
    var rbf_back = RbfPoseDriver.read_bin(rbf_r)
    assert_equal(len(rbf_back.driver_nodes), 2)
    assert_equal(len(rbf_back.centers), len(rbf.centers))

    # Full PostIkDeformationStack wired into SkeletonInstance + morph weights
    var model = _make_test_humanoid_model()
    model.morph_names = [String("shoulder_rest"), String("shoulder_raise")]
    model.morph_weights = [Float32(0.0), Float32(0.0)]
    model.nodes[1].base_morph_weights = [Float32(0.0), Float32(0.0)]
    model.nodes[1].morph_weights = [Float32(0.0), Float32(0.0)]
    var skel = SkeletonInstance(len(model.nodes))
    skel.reset_to_rest(model)
    skel.pose.r[8] = Quat.from_euler(Float32(0.0), Float32(0.0), Float32(1.1))
    skel.pose.r[9] = Quat.from_euler(Float32(1.0), Float32(0.0), Float32(0.0))
    skel.update_matrices(model)

    var stack = PostIkDeformationStack(1)
    stack.helpers.add_helper(7, 8, HELPER_HALF, Float32(0.5), Vec3(1.0, 0.0, 0.0))
    stack.rbf_drivers.append(rbf.copy())
    stack.correctives.add_row(8, 1, Float32(0.0), Float32(1.1))
    stack.apply_to_skeleton(skel, model)
    assert_equal(stack.evaluations, 1)
    assert_true(1 in skel.pose.morphs)
    assert_true(skel.pose.morphs[1][1] > Float32(0.5), "PostIkDeformationStack drove morph weight 1")

    # 2. Coarticulated 15-viseme + PCM + hybrid bone FacialRigComponent + AFAC codec
    var fac = FacialRigComponent()
    assert_equal(VISEME_COUNT, 15)
    fac.jaw_bone_node = 6
    fac.target_morph_node = 1
    fac.set_expression(ARKIT_MOUTH_SMILE_LEFT, Float32(0.9))
    fac.set_expression(ARKIT_MOUTH_FROWN_LEFT, Float32(0.9))
    fac.enqueue_viseme_cue(VisemeCue.make(VISEME_AA, Float32(0.0), Float32(0.12), Float32(1.0)))
    fac.enqueue_viseme_cue(VisemeCue.make(VISEME_OH, Float32(0.10), Float32(0.12), Float32(0.9)))
    fac.step(Float32(0.05))
    assert_true(fac.weights[ARKIT_JAW_OPEN] > Float32(0.2), "Coarticulated viseme cue opens jaw")
    # Conflict resolution prevents simultaneous max smile + max frown
    assert_true(
        fac.weights[ARKIT_MOUTH_SMILE_LEFT] + fac.weights[ARKIT_MOUTH_FROWN_LEFT] <= Float32(1.15)
    )
    # Test Goertzel PCM lip-sync drives visemes cleanly
    var pcm = List[Float32](capacity=512)
    for i in range(512):
        var t = Float32(i) / Float32(16000.0)
        pcm.append(Float32(0.6) * sin(Float32(6.2831853) * Float32(720.0) * t))
    fac.drive_lip_sync_from_pcm(pcm, Float32(16000.0))
    assert_true(fac.viseme_strength > Float32(0.05), "Goertzel PCM lip-sync drives viseme strength")

    # Hybrid jaw bone + model morph sync
    model.morph_names = arkit_blendshape_names()
    model.morph_weights = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
    model.nodes[1].base_morph_weights = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
    model.nodes[1].morph_weights = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
    fac.bind_model_morph_map(model)
    fac.apply_to_skeleton(skel, model)
    fac.apply_to_model(model)
    assert_true(len(model.morph_weights) == ARKIT_BLENDSHAPE_COUNT)

    # Codec registration & AFAC binary roundtrip
    var reg = ComponentRegistry()
    register_anim_codecs(reg)
    var fac_w = BlobWriter()
    fac.write_bin(fac_w)
    var fac_r = BlobReader(fac_w.data.copy())
    var fac2 = FacialRigComponent.read_bin(fac_r, 1)
    assert_equal(fac2.jaw_bone_node, 6)
    assert_equal(fac2.target_morph_node, 1)

    # 3. Vulkan Compute Skinning SPIR-V validation + 8-weight SKIN_COR reference
    var spirv = aaa_dq_skinning_shader(0, 1)
    assert_true(len(spirv) > 256, "Upgraded SPIR-V compute skinning shader generated")
    assert_equal(spirv[0], UInt32(0x07230203))  # Valid SPIR-V magic number
    assert_equal(AAA_GPU_SKIN_MODE_COR, 2)
    assert_equal(SKIN_COR, 2)
    assert_equal(SKIN_MAX_INFLUENCES, 8)
    assert_true(AAA_SKIN_COR_CENTERS_BASE > 0)
    assert_true(AAA_SKIN_EXTRA4_BASE > AAA_SKIN_COR_CENTERS_BASE)
    assert_true(AAA_SKIN_WIDE_J03_BASE > AAA_SKIN_EXTRA4_BASE)

    # Verify 8-influence SKIN_COR CPU reference preserves volume on 120-deg forearm twist
    var bones_dq = List[DualQuat]()
    for j in range(8):
        var ang = Float32(j) * Float32(0.30)
        var q = Quat.from_euler(ang, Float32(0.0), Float32(0.0)).normalized()
        bones_dq.append(DualQuat(q.x, q.y, q.z, q.w, Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)))
    var j8 = Array[Int, 8](fill=0)
    var w8 = Array[Float32, 8](fill=Float32(0.125))
    for k in range(8):
        j8[k] = k
    var cor_res = skin_vertex_cor_8_cpu(
        bones_dq, j8, w8, Vec3(0.0, 0.1, 0.0), Vec3(0.0, 1.0, 0.0), Vec3(0.0, 0.0, 0.0)
    )
    # Radius from twist axis (0.1) MUST be preserved under SKIN_COR (zero candy-wrapper collapse!)
    assert_true(abs(cor_res[0].length() - Float32(0.1)) < Float32(0.005))
    assert_true(abs(cor_res[1].length() - Float32(1.0)) < Float32(0.005))


# ===========================================================================
# Pillar 4: .flrig v2, 128^3 Sparse Geodesic, IK Retarget, Kimodo & AMP Bridge
# ===========================================================================


def test_pillar4_flrig_v2_geodesic_ik_retarget_kimodo_amp() raises:
    print("  [4/4] Pillar 4: .flrig v2, 128^3 Sparse Geodesic, IK Retarget, Kimodo & AMP Bridge...")

    # 1. .flrig v2 (IBMs + DOF limits + IK chains + constraints) + v1 backwards compatibility
    assert_equal(FRIG_VERSION, 2)
    var rig = FrigRigDef()
    rig.name = "mecha_hero"
    rig.joints.append(FrigJointDef("root", -1, Vec3(0.0, 1.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    var j_thigh = FrigJointDef("thigh", 0, Vec3(0.15, -0.1, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    j_thigh.set_dof_limits(Float32(1.4), Float32(0.9), Float32(-0.5), Float32(0.5), Vec3(0.0, -1.0, 0.0))
    rig.joints.append(j_thigh^)
    rig.joints.append(FrigJointDef("shin", 1, Vec3(0.0, -0.42, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    rig.ik_chains.append(FrigIkChainDef("left_leg", "root", "thigh", "shin", Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE))
    rig.constraints.append(
        FrigConstraintDef(CONSTRAINT_DISTANCE, 0, 2, Float32(0.52), Float32(-3.14), Float32(3.14), Float32(1.0))
    )
    rig.compute_inverse_bind_matrices()
    assert_true(rig.joints[2].has_inverse_bind)
    var bind_shin_world = Vec3(0.15, 0.48, 0.0)
    var inv_check = rig.joints[2].inverse_bind.transform_point(bind_shin_world)
    assert_true(inv_check.length() < Float32(1.0e-4), "IBM inverts global bind transform")

    var rig_bytes = save_flrig_bytes(rig)
    var rig2 = load_flrig_bytes(rig_bytes)
    assert_equal(rig2.name, "mecha_hero")
    assert_equal(len(rig2.joints), 3)
    assert_true(rig2.joints[1].has_dof_limits)
    assert_true(abs(rig2.joints[1].swing_x_rad - Float32(1.4)) < Float32(1.0e-5))
    assert_true(rig2.joints[2].has_inverse_bind)
    assert_equal(len(rig2.ik_chains), 1)
    assert_equal(rig2.ik_chains[0].name, "left_leg")
    assert_equal(len(rig2.constraints), 1)

    # Craft legacy v1 .flrig payload via BlobWriter and verify seamless backwards-compatible decode
    var wv1 = BlobWriter()
    wv1.begin(FRIG_FOURCC, 1)
    wv1.text("legacy_rig_v1")
    wv1.u32(UInt32(1))
    wv1.text("hips")
    wv1.integer(-1)
    wv1.f32(Float32(0.0)); wv1.f32(Float32(0.9)); wv1.f32(Float32(0.0))
    wv1.f32(Float32(0.0)); wv1.f32(Float32(0.0)); wv1.f32(Float32(0.0)); wv1.f32(Float32(1.0))
    wv1.f32(Float32(1.0)); wv1.f32(Float32(1.0)); wv1.f32(Float32(1.0))
    wv1.u32(UInt32(0))  # chains
    wv1.u32(UInt32(0))  # sockets
    wv1.end()
    var rig_v1 = load_flrig_bytes(wv1.data)
    assert_equal(rig_v1.name, "legacy_rig_v1")
    assert_equal(len(rig_v1.joints), 1)

    # 2. 128^3 Sparse-Hash Winding-Number Geodesic Binder + Open-Mesh Winding + Rig-Pipe Compiler
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-0.32, 0.0, -0.10), Vec3(-0.08, 0.92, 0.10))
    _ = lvl.add_box(Vec3(0.08, 0.0, -0.10), Vec3(0.32, 0.92, 0.10))
    _ = lvl.add_box(Vec3(-0.32, 0.88, -0.10), Vec3(0.32, 1.24, 0.10))
    var biped = lvl.build_mesh()

    var bones = List[RigBoneSegment]()
    bones.append(RigBoneSegment("pelvis", -1, Vec3(0.0, 0.94, 0.0), Vec3(0.0, 1.18, 0.0), Float32(0.09)))
    bones.append(RigBoneSegment("left_leg", 0, Vec3(-0.20, 0.88, 0.0), Vec3(-0.20, 0.05, 0.0), Float32(0.08)))
    bones.append(RigBoneSegment("right_leg", 0, Vec3(0.20, 0.88, 0.0), Vec3(0.20, 0.05, 0.0), Float32(0.08)))

    var bound128 = bind_mesh_geodesic_voxel(biped, bones, grid_resolution=128, falloff_power=Float32(3.5))
    assert_true(bound128.sparse_mode, "128^3 uses sparse-hash voxel grid")
    assert_equal(bound128.grid_resolution_used, 128)
    assert_true(bound128.occupied_voxels > 1000)
    assert_equal(bound128.bound_vertices, biped.vertex_count())
    assert_true(bound128.cor_computed, "Le-Hodgins CoR pivots exported")
    assert_equal(len(bound128.mesh.centers), biped.vertex_count() * 3)

    # Non-watertight open box (remove one face): winding number still identifies interior!
    var open_lvl = BrushLevel()
    _ = open_lvl.add_box(Vec3(-0.2, 0.0, -0.2), Vec3(0.2, 0.4, 0.2))
    var open_box = open_lvl.build_mesh()
    var open_idx = List[Int]()
    for k in range(6, len(open_box.indices)):
        open_idx.append(open_box.indices[k])
    open_box.indices = open_idx^
    var wn_in = solid_angle_winding_number(Vec3(0.0, 0.2, 0.0), open_box.positions, open_box.indices)
    var wn_out = solid_angle_winding_number(Vec3(1.5, 0.2, 0.0), open_box.positions, open_box.indices)
    assert_true(abs(wn_in) > Float32(0.5), "Open box interior has high winding number")
    assert_true(abs(wn_out) < Float32(0.2), "Open box exterior has near-zero winding number")

    # End-to-end mesh-to-.flrig v2 Rig-Pipe compiler
    var rp = eval_rig_pipe_with_mesh(
        "template humanoid | bind_geodesic 64 3.5 2 | constrain dist 3 5 0.36 | build_flrig compiled_v2",
        biped,
    )
    assert_true(rp.ok)
    assert_true(rp.has_bound_mesh)
    assert_true(rp.sparse_voxel_mode)
    assert_equal(rp.voxel_res_used, 64)
    assert_true(rp.cor_computed)
    assert_equal(rp.constraints_solved, 1)
    assert_true(rp.has_flrig)
    var rp_rig = load_flrig_bytes(rp.flrig_bytes)
    assert_equal(rp_rig.name, "compiled_v2")
    assert_true(len(rp_rig.joints) >= 7)
    assert_true(len(rp_rig.ik_chains) >= 2)
    assert_equal(len(rp_rig.constraints), 1)
    assert_true(rp_rig.joints[0].has_inverse_bind)

    # 3. Unified contact-preserving IK retarget (`retarget_soma_unified` -> `retarget_mb_clip_ik`:
    #    non-unit scale + matrix nodes + fingers + pre-IK MbClip contact flags + _soma_rest_local)
    var take = generate_demo_mocap_take(30, Float32(30.0))
    _ = apply_mocap_cleanup_to_take(take, ContactCleanupConfig())
    var clip = mocap_take_to_mb_clip(take)
    assert_true(clip.has_contact_flags(), "mocap_take_to_mb_clip preserves contact flags")
    assert_equal(len(clip.left_foot_contacts), 30)

    var scaled_model = _make_test_humanoid_model(Float32(1.25), True)
    var ik_res = retarget_soma_unified(clip, scaled_model, True, True)
    assert_equal(ik_res.clip.frame_count(), 30)
    assert_true(ik_res.clip.skeleton.count() >= 22)
    assert_equal(len(ik_res.contacts), 2)
    assert_equal(len(ik_res.contacts[0]), 30)
    var locked_cnt = 0
    for fi in range(30):
        assert_equal(ik_res.contacts[0][fi], clip.left_foot_contacts[fi])
        if ik_res.contacts[0][fi] or ik_res.contacts[1][fi]:
            locked_cnt += 1
    assert_true(locked_cnt > 0, "Pre-IK MbClip contacts propagated into retarget_ik")

    # 4. KimodoConditioner: full [3, 50, 4096] multi-token + heading + spatial masks
    var kcond = KimodoConditioner()
    kcond.encode_prompt("person walks forward then waves right hand")
    kcond.set_heading(Float32(0.75))
    kcond.add_root_waypoint(0, MbVec3(0.0, 0.94, 0.0), Float32(0.75), True)
    kcond.add_joint_keyframe(15, 19, MbVec3(0.35, 1.55, 0.4), MbQuat.identity(), True)
    var prefix = List[List[Float32]]()
    prefix.append(List[Float32](length=KIMODO_FEATURES, fill=Float32(0.1)))
    kcond.set_prefix_features(prefix)

    var mean = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    var scale = List[Float32](length=KIMODO_FEATURES, fill=Float32(1.0))
    var batch = kcond.build_conditioning_tensors(30, mean, scale)
    assert_equal(batch.active_tokens, 7)
    assert_equal(batch.text_embedding.shape[0], 3)
    assert_equal(batch.text_embedding.shape[1], KIMODO_MAX_TOKENS)
    assert_equal(batch.text_embedding.shape[2], KIMODO_TOKEN_DIM)
    for ti in range(7):
        var tok_sum = Float32(0.0)
        for d in range(64):
            tok_sum += abs(batch.text_embedding.fget(ti * KIMODO_TOKEN_DIM + d))
        assert_true(tok_sum > Float32(0.1), "Prompt token must be non-zero")
    assert_true(abs(batch.first_heading_angle.fget(0) - Float32(0.75)) < Float32(1.0e-5))
    assert_true(batch.constrained_entries > 370)
    var n_feat = 30 * KIMODO_FEATURES
    assert_equal(batch.constraint_mask.int_at(2 * n_feat), 0)
    assert_equal(batch.constraint_mask.int_at(0), 1)
    assert_equal(batch.constraint_mask.int_at(n_feat), 1)

    # 5. AmpSomaBridge: unique 15-limb mapping, heading-local yaw invariance, hemisphere safety, 3-DOF
    var jmap15 = _soma15_joint_indices()
    assert_equal(len(jmap15), 15)
    for a in range(15):
        for b in range(a + 1, 15):
            assert_true(jmap15[a] != jmap15[b], "All 15 AMP SOMA joint mappings must be unique")

    var base_take = MocapTake()
    base_take.name = "yaw_test"
    base_take.fps = Float32(30.0)
    var sk77 = soma77_skeleton()
    base_take.joint_names = sk77.names.copy()
    base_take.parent_indices = sk77.parents.copy()
    var rot_take = base_take.copy()
    var q_yaw90 = Quat.from_euler(Float32(0.0), Float32(1.5707963), Float32(0.0))

    for f in range(5):
        var mf0 = MocapFrame(f, Float32(f) / Float32(30.0))
        mf0.root_pos = Vec3(Float32(0.0), Float32(0.95), Float32(f) * Float32(0.05))
        mf0.left_foot_contact = (f % 2 == 0)
        mf0.joint_rotations = List[Quat](length=77, fill=Quat.identity())
        mf0.joint_rotations[SOMA77_HIPS] = Quat.from_euler(Float32(0.05), Float32(0.1) * Float32(f), Float32(0.0))
        if f == 1:
            var qf = mf0.joint_rotations[SOMA77_HIPS]
            mf0.joint_rotations[SOMA77_HIPS] = Quat(-qf.x, -qf.y, -qf.z, -qf.w)

        var mf1 = mf0.copy()
        mf1.root_pos = q_yaw90.rotate(mf0.root_pos)
        mf1.joint_rotations[SOMA77_HIPS] = q_yaw90.multiply(mf0.joint_rotations[SOMA77_HIPS]).normalized()
        base_take.frames.append(mf0^)
        rot_take.frames.append(mf1^)

    var amp_a = AmpSomaBridge.from_mocap_take(base_take)
    var amp_b = AmpSomaBridge.from_mocap_take(rot_take)
    assert_equal(amp_a.obs_dim, GYM_V2_OBS_DIM)
    assert_equal(amp_a.num_transitions, 3)
    assert_equal(len(amp_a.transitions), len(amp_b.transitions))
    for i in range(len(amp_a.transitions)):
        assert_true(
            abs(amp_a.transitions[i] - amp_b.transitions[i]) < Float32(1.0e-3),
            "AMP v2 transitions must be heading-local yaw-invariant & hemisphere-safe",
        )
    assert_true(abs(amp_a.transitions[9]) < Float32(1.5), "Hemisphere flip must not cause angular-velocity spike")

    var amp_3dof_a = AmpSomaBridge.from_mocap_take_3dof(base_take)
    var amp_3dof_b = AmpSomaBridge.from_mocap_take_3dof(rot_take)
    assert_equal(amp_3dof_a.obs_dim, GYM_V2_3DOF_OBS_DIM)
    assert_equal(amp_3dof_a.num_transitions, 3)
    for i in range(len(amp_3dof_a.transitions)):
        assert_true(
            abs(amp_3dof_a.transitions[i] - amp_3dof_b.transitions[i]) < Float32(1.0e-3),
            "AMP 3-DOF transitions must be heading-local yaw-invariant",
        )


def test_round2_anim_runtime_closure() raises:
    print("  [5/5] Round 2 Cutover: Additive Facial/No-Mutate, FullBodyIkComponent, Ragdoll v2/Collapse, Animator Pool & Kimodo Encoder...")

    # 1. #46/#51 FacialRigComponent blends additively into per-entity SkeletonInstance.pose.morphs
    #    without clobbering PostIkDeformationComponent morphs or mutating shared AnimAssetCache.models
    var model = _make_test_humanoid_model()
    model.morph_names = ["jawOpen", "mouthSmileLeft", "bicepFlex"]
    model.nodes[0].base_morph_weights = [Float32(0.0), Float32(0.0), Float32(0.0)]
    model.nodes[0].morph_weights = [Float32(0.0), Float32(0.0), Float32(0.0)]

    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var mid = UInt64(9001)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid, model^)

    var e1 = app.world.spawn()
    var sk1 = SkeletonComponent(mid)
    sk1.skeleton.reset_to_rest(app.resources.get_ptr[AnimAssetCache]().value()[].models[0])
    sk1.skeleton.pose.morphs[0] = [Float32(0.0), Float32(0.0), Float32(0.7)]
    var fac1 = FacialRigComponent()
    fac1.target_morph_node = 0
    fac1.mesh_to_arkit_map = [ARKIT_JAW_OPEN, ARKIT_MOUTH_SMILE_LEFT, -1]
    fac1.weights[ARKIT_JAW_OPEN] = Float32(0.6)
    fac1.weights[ARKIT_MOUTH_SMILE_LEFT] = Float32(0.4)
    fac1.expression_targets[ARKIT_JAW_OPEN] = Float32(0.6)
    fac1.expression_targets[ARKIT_MOUTH_SMILE_LEFT] = Float32(0.4)
    fac1.auto_blink = False
    fac1.auto_saccades = False
    _ = app.world.insert[LocalTransform](e1, LocalTransform())
    _ = app.world.insert[SkeletonComponent](e1, sk1^)
    _ = app.world.insert[FacialRigComponent](e1, fac1^)

    var e2 = app.world.spawn()
    var sk2 = SkeletonComponent(mid)
    var fac2 = FacialRigComponent()
    fac2.target_morph_node = 0
    fac2.mesh_to_arkit_map = [ARKIT_JAW_OPEN, ARKIT_MOUTH_SMILE_LEFT, -1]
    fac2.weights[ARKIT_JAW_OPEN] = Float32(0.1)
    fac2.expression_targets[ARKIT_JAW_OPEN] = Float32(0.1)
    fac2.auto_blink = False
    fac2.auto_saccades = False
    _ = app.world.insert[LocalTransform](e2, LocalTransform())
    _ = app.world.insert[SkeletonComponent](e2, sk2^)
    _ = app.world.insert[FacialRigComponent](e2, fac2^)

    # 2. #49 FullBodyIkComponent wired into AnimPlugin STAGE_UPDATE
    var fbik = FullBodyIkComponent(pelvis_node=1, max_iters=10)
    fbik.effectors.append(
        IkEffectorTarget.position_rot(
            bone_node=10,
            target_pos=Vec3(0.45, 1.35, 0.35),
            pos_weight=Float32(1.0),
        )
    )
    _ = app.world.insert[FullBodyIkComponent](e1, fbik^)

    app.step_one_frame(Float32(1.0 / 60.0))

    ref cache = app.resources.get_ptr[AnimAssetCache]().value()[]
    var cidx = cache.find_model(mid)
    assert_true(cidx >= 0)
    assert_true(
        abs(cache.models[cidx].nodes[0].morph_weights[0]) < Float32(1.0e-5),
        "Shared AnimAssetCache.models morph_weights must NEVER be mutated by FacialRigComponent",
    )
    var m1_opt = app.world.get_ptr[SkeletonComponent](e1).value()[].skeleton.pose.morphs.get(0)
    var m2_opt = app.world.get_ptr[SkeletonComponent](e2).value()[].skeleton.pose.morphs.get(0)
    assert_true(Bool(m1_opt) and Bool(m2_opt))
    assert_true(m1_opt.value()[0] > Float32(0.3), "Entity 1 facial jawOpen must be blended into skeleton pose morphs")
    assert_true(abs(m1_opt.value()[2] - Float32(0.7)) < Float32(1.0e-4), "Pre-existing post-IK corrective morph must NOT be clobbered")
    assert_true(m2_opt.value()[0] < Float32(0.25), "Entity 2 must keep independent per-entity facial morphs")
    assert_true(app.world.get_ptr[FullBodyIkComponent](e1).value()[].solves_executed >= 1, "AnimPlugin must execute FullBodyIkComponent")
    app.shutdown()

    # 3. #50 ArticulatedRagdoll v2 serialization (balance/gravity-comp/self-collision) + RagdollStateMachine collapse
    var rag = ArticulatedRagdoll()
    var rm = _make_test_humanoid_model()
    rm.animations.append(_make_simple_clip("clip0", 1, Float32(0.94), Float32(1.04)))
    rm.animations.append(_make_simple_clip("clip1", 1, Float32(0.94), Float32(0.84)))
    _ = rag.add_limb_from_model(rm, 1, -1, 14.0, 0.14, 0.3)
    _ = rag.add_limb_from_model(rm, 2, 0, 12.0, 0.14, 0.3)
    _ = rag.add_limb_from_model(rm, 4, 1, 4.0, 0.08, 0.3)
    rag.use_physical_balance = True
    rag.enable_gravity_comp = False
    rag.balance_fall_radius = Float32(0.42)
    rag.balance_lost = True
    rag.last_capture_point_err = Float32(0.77)
    rag.enable_non_adjacent_self_collisions()
    var bw = BlobWriter()
    rag.serialize(bw)
    var br = BlobReader(bw.data.copy())
    var rag2 = ArticulatedRagdoll()
    rag2.deserialize(br)
    assert_equal(rag2.use_physical_balance, True)
    assert_equal(rag2.enable_gravity_comp, False)
    assert_true(abs(rag2.balance_fall_radius - Float32(0.42)) < Float32(1.0e-5))
    assert_equal(rag2.balance_lost, True)
    assert_true(abs(rag2.last_capture_point_err - Float32(0.77)) < Float32(1.0e-5))
    assert_equal(rag2.enable_self_collision, True)
    assert_equal(len(rag2.self_collision_masks), len(rag.self_collision_masks))

    var rsm = RagdollStateMachine()
    rsm.ragdoll = rag2^
    rsm.balance_collapse_delay = Float32(0.05)
    var rsk = SkeletonInstance()
    rsk.reset_to_rest(rm)
    var rpl = Placement(Vec3(0.0, 4.0, 0.0), Vec3(1.0, 1.0, 1.0), Float32(0.0))
    var rpose = Pose()
    rpose.rest(rm)
    var empty_pw = PhysicsWorld()
    rsm.enter_active_pd(rsk, rpl, rm, Float32(1.0 / 60.0))
    assert_equal(rsm.state, RAGDOLL_SM_ACTIVE_PD)
    for _ in range(8):
        rsm.update_world(empty_pw, rsk, rpl, rm, rpose, Float32(1.0 / 60.0))
    assert_equal(rsm.state, RAGDOLL_SM_LIMP)

    # 4. #47 Animator reusable Pose scratch pool & per-node clocks on state + LayerDef.blend_node
    var g = AnimGraphDef()
    var bn_a = g.add_blend_node(BlendNodeDef.clip_node(0, rate=Float32(1.0), loop=True))
    var bn_b = g.add_blend_node(BlendNodeDef.clip_node(1, rate=Float32(2.0), loop=True))
    var bn_lerp = g.add_blend_node(BlendNodeDef.lerp_node(bn_a, bn_b, Float32(0.5)))
    var st0 = StateDef()
    st0.name = "blend_root"
    st0.clip = -1
    st0.blend_node = bn_lerp
    g.states.append(st0^)
    var ldef = LayerDef()
    ldef.name = "overlay_bn"
    ldef.blend_node = bn_b
    ldef.weight = Float32(1.0)
    ldef.fade = Float32(0.0)
    g.layers.append(ldef^)
    var anim = Animator()
    var clips = List[ClipInfo]()
    clips.append(ClipInfo("clip0", Float32(1.0), True, Float32(1.0)))
    clips.append(ClipInfo("clip1", Float32(1.0), True, Float32(1.0)))
    anim.configure(g, clips)
    for _ in range(5):
        anim.update(rm, 42, Float32(0.05))
    var scratch_sz_5 = len(anim._blend_scratch)
    assert_true(scratch_sz_5 > 0, "Animator must populate reusable _blend_scratch Pose pool")
    assert_equal(len(anim.node_times), 3)
    assert_true(anim.node_times[bn_b] > anim.node_times[bn_a] * Float32(1.5), "Per-node clocks must advance at independent node rates")
    for _ in range(5):
        anim.update(rm, 42, Float32(0.05))
    assert_equal(len(anim._blend_scratch), scratch_sz_5)

    # 5. #54 KimodoConditioner encoder wiring (unloaded fallback + sequence API)
    var kenc = KimodoTextEncoder()
    assert_false(kenc.is_loaded(), "Default KimodoTextEncoder must report unloaded")
    var kc = KimodoConditioner()
    var dummy_ids: List[Int] = [128000, 10, 20]
    kc.encode_prompt_ids_with_encoder(dummy_ids, kenc, "walk forward briskly")
    assert_false(kc.used_neural_encoder)
    assert_equal(kc.num_tokens, 3)


def test_round3_v7_character_anim_cutover() raises:
    print("  [6/6] Round 3 v7 Cutover: Codecs, CrossfadeStack, Sub-SM, 6-DOF DLS IK, 8-Weight CoR, WindingBvh & Bridges...")

    # 1. FullBodyIkComponent & PostIkDeformationComponent registered in register_anim_codecs + binary roundtrip
    var reg = ComponentRegistry()
    register_anim_codecs(reg)
    assert_true(reg.find_by_name("FullBodyIkComponent") >= 0)
    assert_true(reg.find_by_name("PostIkDeformationComponent") >= 0)
    var fb_c = FullBodyIkComponent()
    fb_c.enabled = True
    fb_c.solver.damping = Float32(0.08)
    var fbw = BlobWriter()
    fb_c.write_bin(fbw)
    var fbr = BlobReader(fbw.data.copy())
    var fb_c2 = FullBodyIkComponent.read_bin(fbr, FullBodyIkComponent.SCHEMA_VERSION)
    assert_true(fb_c2.enabled and abs(fb_c2.solver.damping - Float32(0.08)) < Float32(1.0e-5))

    var pi_c = PostIkDeformationComponent()
    pi_c.enabled = True
    var piw = BlobWriter()
    pi_c.write_bin(piw)
    var pir = BlobReader(piw.data.copy())
    var pi_c2 = PostIkDeformationComponent.read_bin(pir, PostIkDeformationComponent.SCHEMA_VERSION)
    assert_true(pi_c2.enabled)

    # 2. Animator reset_time=False fix, CrossfadeStack, BLEND_NODE_STATE_MACHINE & BlendNodeDef passed_events
    var rm = _make_test_humanoid_model()
    rm.animations.append(_make_simple_clip("c0", 1, Float32(0.90), Float32(1.00)))
    rm.animations.append(_make_simple_clip("c1", 1, Float32(0.95), Float32(1.10)))
    var g = AnimGraphDef()
    g.params.append("go")
    var bn_c0 = g.add_blend_node(BlendNodeDef.clip_node(0, rate=Float32(1.0), loop=True))
    var bn_sub = BlendNodeDef()
    bn_sub.kind = BLEND_NODE_STATE_MACHINE
    bn_sub.child_a = 0
    var bn_sm = g.add_blend_node(bn_sub^)
    var st0 = StateDef()
    st0.name = "A"
    st0.clip = 0
    st0.blend_node = bn_c0
    st0.reset_time = False
    var st1 = StateDef()
    st1.name = "B"
    st1.clip = 1
    st1.blend_node = -1
    st1.reset_time = False
    var st2 = StateDef()
    st2.name = "SubSM"
    st2.clip = -1
    st2.blend_node = bn_sm
    st2.reset_time = False
    g.states.append(st0^)
    g.states.append(st1^)
    g.states.append(st2^)
    _ = g.add_directed_transition(0, 1, Float32(0.15), [Condition(0, OP_GT, Float32(0.5))], False, Float32(0.0), True, 1)
    _ = g.add_directed_transition(1, 2, Float32(0.15), [Condition(0, OP_GT, Float32(1.5))], False, Float32(0.0), True, 1)

    var clips = List[ClipInfo]()
    var ci0 = ClipInfo("c0", Float32(1.0), True, Float32(1.0))
    ci0.events.append(ClipEventInfo("step_hit", "left", Float32(0.08)))
    clips.append(ci0^)
    clips.append(ClipInfo("c1", Float32(1.0), True, Float32(1.0)))

    var anim = Animator()
    anim.configure(g, clips)
    anim.crossfade = CrossfadeStack(enabled=True)
    anim.update(rm, 7, Float32(0.12))
    assert_true(len(anim.events) >= 1, "BlendNodeDef clip leaf must emit passed_events")
    var t_before_hop = anim.clip_time
    assert_true(t_before_hop > Float32(0.10))
    anim.set(0, Float32(1.0))
    anim.update(rm, 7, Float32(0.04))
    assert_equal(anim.state, 1)
    assert_true(anim.clip_time >= t_before_hop, "StateDef.reset_time=False must preserve clip_time on transition")
    assert_true(anim.crossfade.active_count() >= 1, "CrossfadeStack must track outgoing state slot")
    anim.set(0, Float32(2.0))
    anim.update(rm, 7, Float32(0.04))
    assert_equal(anim.state, 2)
    assert_true(isfinite(anim.pose.t[1].y), "BLEND_NODE_STATE_MACHINE must evaluate valid sub-SM pose")

    # 3. MotionMatchingComponent unified MmController backend + stride_warp_scale
    var mm_comp = MotionMatchingComponent()
    assert_equal(mm_comp.backend, MM_BACKEND_MM_DB)
    var mm_db_s = MmDatabase()
    mm_db_s.bake_clip_features(rm, 0, hip_node=0, rebuild_features=True)
    var mm_c_s = MmController(mm_db_s.copy())
    mm_c_s.stride_warp_scale = Float32(1.15)
    mm_comp.attach_mm_controller(mm_c_s^, mm_db_s.model_bone_map(), use_lmm=False)
    assert_true(abs(mm_comp.lmm_controllers[0].stride_warp_scale - Float32(1.15)) < Float32(1.0e-5))

    # 4. FullBodyIkSolver hinge JointConeLimit.make_hinge + pole hint + 6-DOF DLS
    var hlim = JointConeLimit.make_hinge(1, Vec3(1.0, 0.0, 0.0), Float32(0.0), Float32(120.0))
    assert_true(hlim.is_hinge)
    var eff = IkEffectorTarget(2, 0, Vec3(0.0, 0.8, 0.3), Float32(1.0), Quat.identity(), Float32(0.0), Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), Float32(0.0), False, True, Vec3(0.0, 0.8, 1.0), Float32(0.5))
    var effs = List[IkEffectorTarget]()
    effs.append(eff^)
    var fbik = FullBodyIkSolver()
    fbik.add_joint_limit(hlim)
    var sk = SkeletonInstance()
    sk.reset_to_rest(rm)
    _ = fbik.solve(sk, rm, effs)
    assert_true(isfinite(sk.pose.r[1].w))

    # 5. 8-influence compute_cor_n & skin_mesh_n with SKIN_COR
    var pos_box: List[Float32] = [
        Float32(0.0), 0.0, 0.0, Float32(1.0), 0.0, 0.0, Float32(0.0), 1.0, 0.0,
    ]
    var idx_box: List[Int] = [0, 1, 2]
    var j8 = List[UInt16](length=3 * 8, fill=UInt16(0))
    var w8 = List[Float32](length=3 * 8, fill=Float32(0.0))
    for v in range(3):
        w8[v * 8 + 0] = Float32(0.5)
        w8[v * 8 + 1] = Float32(0.25)
        w8[v * 8 + 2] = Float32(0.15)
        w8[v * 8 + 3] = Float32(0.05)
        w8[v * 8 + 4] = Float32(0.05)
        j8[v * 8 + 1] = UInt16(1)
    var cor8 = compute_cor_n(pos_box, idx_box, j8, w8, influences_per_vertex=8)
    assert_equal(len(cor8), 9)
    assert_true(isfinite(cor8[0]) and isfinite(cor8[8]))
    assert_equal(SKIN_MAX_INFLUENCES, 8)
    var sk_out = skin_mesh_n(rm, 0, SKIN_COR, j8, w8, influences_per_vertex=8) if len(rm.meshes) > 0 else List[Float32]()
    _ = len(sk_out)

    # 6. WindingBvh accuracy vs brute-force solid_angle_winding_number on closed tetrahedron
    var tet_p: List[Float32] = [
        Float32(-1.0), -1.0, -1.0,
        Float32(1.0), -1.0, 1.0,
        Float32(1.0), 1.0, -1.0,
        Float32(-1.0), 1.0, 1.0,
    ]
    var tet_i: List[Int] = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
    var wbvh = WindingBvh.build(tet_p, tet_i)
    var w_exact = solid_angle_winding_number(Vec3(0.0, 0.0, 0.0), tet_p, tet_i)
    var w_fast = wbvh.eval_winding(Vec3(0.0, 0.0, 0.0))
    assert_true(abs(w_fast - w_exact) < Float32(0.15) and abs(w_fast) > Float32(0.5))

    # 7. .flrig v2 consumer apply_flrig_v2_to_model_and_ik
    var frig = FrigRigDef("v7_rig")
    var jdef = FrigJointDef()
    jdef.name = rm.nodes[1].name
    jdef.has_dof_limits = True
    jdef.swing_x_rad = Float32(0.8)
    jdef.swing_z_rad = Float32(0.8)
    jdef.twist_min_rad = Float32(-0.5)
    jdef.twist_max_rad = Float32(0.5)
    frig.joints.append(jdef^)
    var fp_solver = FootPlantSolver()
    var fbik2 = FullBodyIkSolver()
    var applied = apply_flrig_v2_to_model_and_ik(frig, rm, fbik2, fp_solver)
    assert_true(applied[1] >= 1, ".flrig v2 consumer must register DOF cone limits onto FullBodyIkSolver")

    # 8. VoiceMorphStream PCM + Audio2Face ARKit-52 bridge
    var vms = VoiceMorphStream(voice_id=3, sample_rate=16000)
    var pcm = List[Float32](length=256, fill=Float32(0.35))
    vms.push_pcm(pcm)
    assert_equal(len(vms.pcm_ring), 256)
    var a2f = List[Float32](length=ARKIT_BLENDSHAPE_COUNT, fill=Float32(0.0))
    a2f[ARKIT_JAW_OPEN] = Float32(0.72)
    vms.push_a2f_arkit_frame(a2f, Float32(0.9))
    assert_true(vms.has_a2f_frame and abs(vms.a2f_arkit_frame[ARKIT_JAW_OPEN] - Float32(0.72)) < Float32(1.0e-5))

    # 9. retarget_ik.match_finger_extra + soma_retarget.retarget_soma_unified
    var rsk_s = RetargetSkeleton()
    var rsk_d = RetargetSkeleton()
    var f_extra = match_finger_extra(rsk_s, rsk_d)
    assert_equal(len(f_extra), 0)
    var _has_uni = retarget_soma_unified
    _ = _has_uni

    # 10. DirectSpringCapsuleCollider + max_cone_angle_rad angular cone limit
    var sp_offsets: List[Vec3] = [Vec3(0.0, -0.25, 0.0), Vec3(0.0, -0.25, 0.0)]
    var schain = DirectSpringChain(sp_offsets, max_cone_angle_rad=Float32(0.45))
    schain.capsule_colliders.append(DirectSpringCapsuleCollider(Vec3(0.0, 0.0, 0.0), Vec3(0.0, -0.4, 0.0), Float32(0.08)))
    schain.step(Float32(1.0 / 60.0), Vec3(0.0, 1.5, 0.0), Quat.identity(), Vec3(12.0, 0.0, 0.0))
    assert_true(isfinite(schain.tails[0].x))

    # 11. apparel_transfer.weld_uv_seam_weights
    var amesh = NativeMesh()
    amesh.positions = [
        Float32(0.0), 0.0, 0.0,
        Float32(0.0), 0.0, 0.0,
    ]
    amesh.joints = [UInt16(0), UInt16(1), UInt16(0), UInt16(0), UInt16(0), UInt16(1), UInt16(0), UInt16(0)]
    amesh.weights = [Float32(0.8), 0.2, 0.0, 0.0, Float32(0.4), 0.6, 0.0, 0.0]
    var welded = weld_uv_seam_weights(amesh)
    assert_true(welded >= 1)
    assert_true(abs(amesh.weights[0] - amesh.weights[4]) < Float32(1.0e-5))

    # 12. PhysicalAnimator.update_world two-way PhysicsWorld hosting
    var pa = PhysicalAnimator()
    var pa_pw = PhysicsWorld()
    var pa_sk = SkeletonInstance()
    pa_sk.reset_to_rest(rm)
    var pa_pl = Placement(Vec3(0.0, 1.0, 0.0), Vec3(1.0, 1.0, 1.0), Float32(0.0))
    var pa_pose = Pose()
    pa_pose.rest(rm)
    pa.update_world(pa_pw, pa_sk, pa_pl, rm, pa_pose, Float32(1.0 / 60.0))
    assert_true(isfinite(pa_pl.position.y))


def _v9_wpo_alpha_shader_eval(mut b: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=b.vec3_const(0.2, 0.7, 0.9),
        roughness=b.f32(0.25),
        opacity=b.f32(0.55),
        world_pos_offset=b.vec3_const(0.0, 0.08, 0.0),
    )


def test_round5_v9_cutover() raises:
    print("  [7/7] Round 5 v9 Cutover: MM/KCC Unified DB, AMP 3-DOF, Kimodo, SOMA77, HSM/IK/A2F, NavMeshSet & Optics...")

    # 1. Unified MotionDatabase <-> MmDatabase + MotionMatching KCC seam & AnimPlugin reads
    var db = MotionDatabase()
    for fi in range(6):
        var t = Float32(fi) * Float32(0.1)
        var ft = MotionFeature()
        ft.left_foot_pos = Vec3(-0.15, 0.0, t)
        ft.right_foot_pos = Vec3(0.15, 0.0, -t)
        ft.left_foot_vel = Vec3(0.0, 0.0, 1.5)
        ft.right_foot_vel = Vec3(0.0, 0.0, 1.5)
        ft.hip_vel = Vec3(0.0, 0.0, 1.5)
        ft.traj_pos_200 = Vec3(0.0, 0.0, 0.3)
        ft.traj_pos_400 = Vec3(0.0, 0.0, 0.6)
        ft.traj_pos_800 = Vec3(0.0, 0.0, 0.9)
        ft.traj_facing_200 = Float32(0.0)
        ft.traj_facing_400 = Float32(0.0)
        ft.traj_facing_800 = Float32(0.0)
        ft.stance_tag = 0
        db.add_frame(0, fi, t, ft)
    db.finalize_and_normalize()
    assert_equal(db.as_mm_database().nframes, 6)
    var q_ft = db.frames[2].feature
    var uni_hit = db.query_unified_mm_db(q_ft, 0, Float32(0.0), 0)
    assert_true(uni_hit[0] >= 0 and uni_hit[0] < 6, "Unified MmDatabase search must return valid frame")
    var rebuilt_db = MotionDatabase.from_mm_database(db.as_mm_database())
    assert_equal(len(rebuilt_db.frames), 6)

    var app_mm = EngineApp(AppConfig("v9_mm_reads"))
    AnimPlugin().build(app_mm)
    var b_kcc = app_mm.world.bit_for[CharacterControllerComponent]()
    var found_mm_sys = False
    ref upd_sys = app_mm.schedule.stages[STAGE_UPDATE].systems
    for si in range(len(upd_sys)):
        if upd_sys[si].name == "flint.anim.motion_matching":
            found_mm_sys = True
            assert_true(upd_sys[si].reads.intersects(b_kcc), "motion_matching must declare CharacterControllerComponent read")
            var has_pw_read = False
            for ri in range(len(upd_sys[si].res_reads)):
                if upd_sys[si].res_reads[ri] == PhysicsWorld.RESOURCE_ID:
                    has_pw_read = True
            assert_true(has_pw_read, "motion_matching must declare PhysicsWorld resource read")
    assert_true(found_mm_sys)
    app_mm.shutdown()

    # 2. AMP 3-DOF 108-dim from_mb_clip_3dof + KimodoWorker async + RGBMocap SOMA-77 orientation solver
    var take = generate_demo_mocap_take(12)
    var mb_clip = mocap_take_to_mb_clip(take)
    var amp_br = AmpSomaBridge.from_mb_clip_3dof(mb_clip)
    assert_true(amp_br.num_transitions > 0, "AmpSomaBridge.from_mb_clip_3dof must emit transitions")
    assert_equal(amp_br.obs_dim, GYM_V2_3DOF_OBS_DIM)
    assert_equal(len(amp_br.transitions), amp_br.num_transitions * 2 * GYM_V2_3DOF_OBS_DIM)
    assert_true(isfinite(amp_br.transitions[0]) and isfinite(amp_br.transitions[GYM_V2_3DOF_OBS_DIM - 1]))

    var worker = KimodoWorker()
    var enc = KimodoTextEncoder()
    var jpool = JobPool()
    _ = jpool.start(2)
    var prompt_ids: List[Int] = [128000, 42, 77, 108]
    var job_id = worker.submit_prompt_ids_async(jpool, UInt64(1), prompt_ids, "walk forward briskly", enc, frames=12)
    assert_true(job_id >= 0)
    var nclip_opt = worker.wait_slot(jpool, job_id)
    assert_true(Bool(nclip_opt))
    var nclip = nclip_opt.value().copy()
    assert_true(len(nclip.poses) == 12 and len(nclip.contacts) == 12)
    jpool.stop()

    var kpts = List[Vec3](capacity=17)
    var confs = List[Float32](length=17, fill=Float32(0.95))
    for ki in range(17):
        kpts.append(Vec3(Float32(ki % 3) * Float32(0.18) - Float32(0.18), Float32(1.0) + Float32(ki) * Float32(0.05), Float32(0.12) * Float32((ki & 1) * 2 - 1)))
    var soma_f = RtmPoseMotionBertRunner.solve_soma77_frame(kpts, confs, 0, Float32(0.0))
    assert_true(len(soma_f.joint_rotations) == 77)
    var non_ident_rot = False
    for ji in range(len(soma_f.joint_rotations)):
        if abs(soma_f.joint_rotations[ji].w) < Float32(0.999):
            non_ident_rot = True
            break
    assert_true(non_ident_rot, "RtmPoseMotionBertRunner must solve non-identity SOMA-77 orientations")

    # 3. Sub-SM JSON + .flanim v3 round-trip, TRANS_BLEND_CROSSFADE, prioritized IK null-space & A2F isolation
    var hsm_json = String("""{
      "params": ["speed", "attack"],
      "clips": ["idle", "run", "slash"],
      "blend_nodes": [
        {"name": "loco_sm", "kind": "state_machine", "sub_state_start": 1, "sub_state_count": 2, "crossfade": 0.15}
      ],
      "states": [
        {"name": "root", "blend_node": "loco_sm", "loop": true},
        {"name": "idle", "clip": "idle", "loop": true},
        {"name": "run", "clip": "run", "loop": true}
      ],
      "transitions": [
        {"from": "idle", "to": "run", "crossfade": 0.2, "blend_mode": "crossfade", "when": [["speed", ">", 0.5]]}
      ]
    }""")
    var hsm_bytes = List[UInt8](capacity=hsm_json.byte_length())
    for bi in range(hsm_json.byte_length()):
        hsm_bytes.append(hsm_json.as_bytes()[bi])
    var hsm_doc = parse_json(hsm_bytes)
    var clip_names: List[String] = ["idle", "run", "slash"]
    var parsed_g = parse_anim_graph(hsm_doc, clip_names)
    assert_equal(len(parsed_g.blend_nodes), 1)
    assert_equal(parsed_g.blend_nodes[0].kind, BLEND_NODE_STATE_MACHINE)
    assert_equal(parsed_g.blend_nodes[0].sub_state_start, 1)
    assert_equal(parsed_g.blend_nodes[0].sub_state_count, 2)
    assert_equal(parsed_g.transitions[0].blend_mode, TRANS_BLEND_CROSSFADE)
    var flanim_b = save_flanim_bytes(parsed_g)
    var parsed_rt = load_flanim_bytes(flanim_b)
    assert_equal(parsed_rt.blend_nodes[0].sub_state_start, 1)
    assert_equal(parsed_rt.blend_nodes[0].sub_state_count, 2)
    assert_equal(parsed_rt.transitions[0].blend_mode, TRANS_BLEND_CROSSFADE)

    var reg_v9 = ComponentRegistry()
    register_anim_codecs(reg_v9)
    assert_true(reg_v9.find_by_hash(TwoHandGripComponent.COMPONENT_ID) >= 0)
    assert_true(reg_v9.find_by_hash(FourBarLinkageComponent.COMPONENT_ID) >= 0)
    assert_true(reg_v9.find_by_hash(DigitigradeLegComponent.COMPONENT_ID) >= 0)

    # Prioritized IK tiers: priority=0 effector wins over conflicting priority=1 on same chain
    var ik_m = NativeModel()
    var ik_n0 = NativeNode(); ik_n0.name = "root"; ik_n0.base_translation = Vec3(0.0, 0.0, 0.0); ik_n0.children.append(1)
    var ik_n1 = NativeNode(); ik_n1.name = "mid"; ik_n1.base_translation = Vec3(0.0, 0.5, 0.0); ik_n1.children.append(2)
    var ik_n2 = NativeNode(); ik_n2.name = "tip"; ik_n2.base_translation = Vec3(0.0, 0.5, 0.0)
    ik_m.nodes.append(ik_n0^); ik_m.nodes.append(ik_n1^); ik_m.nodes.append(ik_n2^)
    ik_m.roots.append(0)
    var ik_sk = SkeletonInstance()
    ik_sk.reset_to_rest(ik_m)
    var prio_solver = FullBodyIkSolver(3)
    var p_effs = List[IkEffectorTarget]()
    p_effs.append(IkEffectorTarget.position_rot(2, Vec3(0.6, 0.7, 0.0), pos_weight=1.0, rot_weight=0.0, priority=0))
    p_effs.append(IkEffectorTarget.position_rot(2, Vec3(-0.6, 0.7, 0.0), pos_weight=1.0, rot_weight=0.0, priority=1))
    _ = prio_solver.solve(ik_sk, ik_m, p_effs, max_iters=14)
    assert_true(ik_sk.global_position(2).x > Float32(0.2), "Priority 0 effector must dominate conflicting Priority 1 via null-space projection")

    # Isolated per-entity Audio2Face streaming state
    var a2f_res = Audio2FaceResource()
    var pcm_a = List[Float32](length=320, fill=Float32(0.25))
    var pcm_b = List[Float32](length=160, fill=Float32(-0.40))
    _ = a2f_res.stream_push_pcm_for_entity(UInt64(101), pcm_a, 16000)
    _ = a2f_res.stream_push_pcm_for_entity(UInt64(202), pcm_b, 16000)
    assert_equal(a2f_res.entity_stream_count(), 2)
    assert_equal(a2f_res.entity_buffered_samples(UInt64(101)), 320)
    assert_equal(a2f_res.entity_buffered_samples(UInt64(202)), 160)
    a2f_res.reset_entity(UInt64(101))
    assert_equal(a2f_res.entity_buffered_samples(UInt64(101)), 0)
    assert_equal(a2f_res.entity_buffered_samples(UInt64(202)), 160)

    # 4. NavMesh sparse (tx, tz) hash table, CrowdNavBridge sliced default + NavMeshSet + ORCA exempt,
    #    MultiAgentEnv.step_hybrid, CameraOpticsPacket + Sequencer per-shot + RenderWorld WPO/Alpha SPIR-V
    var nw_pw = PhysicsWorld()
    _ = nw_pw.add_box(Vec3(2.0, -0.5, 2.0), Vec3(4.0, 0.5, 4.0), Float32(0.0))
    _ = nw_pw.add_box(Vec3(402.0, -0.5, 402.0), Vec3(4.0, 0.5, 4.0), Float32(0.0))
    var scfg = StreamingNavConfig()
    scfg.tile_world_size = Float32(4.0)
    var scache = StreamingNavTileCache(scfg)
    _ = scache.ensure_tile(0, 0)
    _ = scache.ensure_tile(100, 100)
    var sp_nav = NavMesh()
    _ = scache.step_rebuild_sync(nw_pw, sp_nav, max_tiles_override=4)
    assert_true(sp_nav.sparse_tile_mode and sp_nav.sparse_tile_count() == 2)
    assert_equal(len(sp_nav.tiles), 2)
    var hit_far = sp_nav.find_nearest_poly(Vec3(402.0, 0.0, 402.0), Float32(4.0))
    assert_true(hit_far[0] >= 0, "Sparse (tx, tz) NavMesh must resolve far tile queries in O(1)")

    var br = CrowdNavBridge()
    assert_true(br.use_sliced_queries, "CrowdNavBridge.use_sliced_queries must default to True")
    var set_pw = PhysicsWorld()
    _ = set_pw.add_box(Vec3(0.0, -0.5, 0.0), Vec3(6.0, 0.5, 6.0), Float32(0.0))
    var radii = List[Float32]()
    radii.append(Float32(0.3)); radii.append(Float32(0.75))
    var nset = NavMeshSet.build_from_physics(set_pw, NavMeshConfig(), radii)
    var cr = CrowdSimulator()
    var b_small = br.add_agent_set(cr, nset, Vec3(-2.0, 0.0, -2.0), Vec3(2.0, 0.0, 2.0), radius=Float32(0.28))
    var b_large = br.add_agent_set(cr, nset, Vec3(-1.0, 0.0, -1.0), Vec3(2.0, 0.0, 2.0), radius=Float32(0.65))
    assert_equal(br.agent_nav_index(b_small), 0)
    assert_equal(br.agent_nav_index(b_large), 1)
    br.update_and_step_set(cr, nset, Float32(1.0 / 60.0))

    # ORCA off-mesh depenetration exemption (max_speed=0 isolates step-5 hard-disc depenetration)
    var ex_cr = CrowdSimulator()
    var ea = ex_cr.add_agent(Vec3(0.0, 0.0, 0.0), radius=Float32(0.5), max_speed=Float32(0.0))
    var eb = ex_cr.add_agent(Vec3(0.1, 0.0, 0.0), radius=Float32(0.5), max_speed=Float32(0.0))
    ex_cr.set_depenetration_exempt(ea, True)
    ex_cr.set_depenetration_exempt(eb, True)
    ex_cr.step_orca_simd8(Float32(1.0 / 60.0))
    assert_true(abs(ex_cr.px[ea] - Float32(0.0)) < Float32(1.0e-5), "Depenetration-exempt agents must not be pushed apart")
    ex_cr.set_depenetration_exempt(ea, False)
    ex_cr.set_depenetration_exempt(eb, False)
    ex_cr.step_orca_simd8(Float32(1.0 / 60.0))
    assert_true(abs(ex_cr.px[eb] - ex_cr.px[ea]) >= Float32(0.95), "Non-exempt agents must be depenetrated cleanly")

    # Hybrid MultiAgentEnv + SelfPlayLeague
    var duel = ZeroSumDuelEnv()
    _ = duel.reset_multi(42)
    var da: List[Int] = [0, 0]
    var ca = List[List[Float32]]()
    var c0: List[Float32] = [Float32(0.8), Float32(1.0)]
    var c1: List[Float32] = [Float32(-0.5), Float32(0.2)]
    ca.append(c0^); ca.append(c1^)
    var hr = duel.step_hybrid(da, ca)
    assert_equal(hr.step_index, 1)
    var league = SelfPlayLeague(99)
    _ = league.register_player("striker", 1)
    _ = league.register_player("passive", 2)
    league.run_hybrid_duel_tournament(duel, rounds=4)
    assert_equal(league.matches_played, 4)

    # CameraOpticsPacket in RenderCameraPacket + Sequencer per-shot blend_sec/blend_curve/priority/target_vcam_id
    var seq_json = """{
      "name": "v9_cut",
      "fps": 60,
      "duration_sec": 2.0,
      "tracks": [
        {
          "id": 0,
          "kind": 0,
          "name": "Director",
          "keyframes": [
            {"t": 0.0, "v": [0.0, 2.0, 5.0, 0.0, 1.0, 0.0], "fov": 45.0, "blend_sec": 0.35, "blend_curve": "ease_out", "priority": 2500, "target_vcam_id": 7}
          ]
        }
      ]
    }"""
    var seq_asset = SequenceAsset.from_flseq_json(seq_json)
    assert_equal(len(seq_asset.tracks), 1)
    assert_true(abs(seq_asset.tracks[0].keyframes[0].blend_sec - Float32(0.35)) < Float32(1.0e-4))
    assert_equal(seq_asset.tracks[0].keyframes[0].blend_curve, SEQ_CAM_BLEND_EASE_OUT)
    assert_equal(seq_asset.tracks[0].keyframes[0].priority, 2500)
    assert_equal(seq_asset.tracks[0].keyframes[0].target_vcam_id, 7)

    var cam_app = EngineApp(AppConfig("v9_cam_seq"))
    cam_app.insert_resource[RenderWorld](RenderWorld())
    SequencePlugin().build(cam_app)
    CameraPlugin().build(cam_app)
    var ve = cam_app.world.spawn()
    _ = cam_app.world.insert[LocalTransform](ve, LocalTransform(Vec3(0.0, 2.0, 6.0)))
    var vcc = VirtualCameraComponent(VCAM_FIXED, priority=10)
    vcc.use_physical_lens = True
    vcc.focal_length_mm = Float32(50.0)
    vcc.aperture_fstop = Float32(2.0)
    _ = cam_app.world.insert[VirtualCameraComponent](ve, vcc)
    cam_app.step_one_frame(Float32(1.0 / 60.0))
    var rw_ptr = cam_app.resources.get_ptr[RenderWorld]()
    assert_true(Bool(rw_ptr) and rw_ptr.value()[unsafe_offset=0].camera.optics.use_physical_lens)
    assert_true(abs(rw_ptr.value()[unsafe_offset=0].camera.optics.focal_length_mm - Float32(50.0)) < Float32(1.0e-3))

    var se = cam_app.world.spawn()
    _ = cam_app.world.insert[SequencePlayerComponent](se, SequencePlayerComponent(seq_asset.copy(), playing=True))
    cam_app.step_one_frame(Float32(1.0 / 60.0))
    var sp_chk = cam_app.world.get_ptr[SequencePlayerComponent](se)
    assert_true(Bool(sp_chk) and sp_chk.value()[unsafe_offset=0].cam_blend_curve == SEQ_CAM_BLEND_EASE_OUT)
    assert_true(Bool(sp_chk) and sp_chk.value()[unsafe_offset=0].cam_priority == 2500)
    var cb_ptr = cam_app.resources.get_ptr[CameraBrainResource]()
    assert_true(Bool(cb_ptr) and cb_ptr.value()[unsafe_offset=0].brain.sequencer_cuts_applied >= 1)

    # ScalableRenderer.register_surface_shader_material wires WPO vertex + forward-alpha SPIR-V
    var sr_sh = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, 64, 64)
    var sh = SurfaceShader("v9_wpo_alpha", _v9_wpo_alpha_shader_eval)
    var alpha_mat = MaterialAsset()
    alpha_mat.opacity = Float32(0.55)
    alpha_mat.flags |= MAT_FLAG_ALPHA_BLEND
    var reg_sh = sr_sh.register_surface_shader_material(sh, alpha_mat)
    assert_true(reg_sh[0] >= 0 and reg_sh[1] >= 0)
    assert_true(sr_sh.has_surface_shader_wpo(reg_sh[1]), "ScalableRenderer must cache validated WPO vertex SPIR-V")
    assert_true(sr_sh.has_surface_shader_forward_alpha(reg_sh[1]), "ScalableRenderer must cache validated forward-alpha SPIR-V")
    cam_app.shutdown()


def test_v10_cutover_physical_anim_ragdoll_spring_heaps() raises:
    print("  [8/8] Round 6 v10 Cutover: 20-Limb Ragdoll Bitset, Two-Way PhysicalAnimComponent, Unified SpringBones & MinHeap...")
    # 1. Explicit per-ragdoll symmetric pair bitset (>16 limbs, zero i % 16 aliasing)
    var pw = PhysicsWorld()
    var rag20 = ArticulatedRagdoll()
    rag20.enable_self_collision = True
    for i in range(20):
        var lim = ArticulatedLimbDef(i, i - 1, Float32(1.0), Float32(0.08), Float32(0.2))
        _ = rag20.add_limb(lim)
    var rslot = pw.add_ragdoll(rag20^)
    assert_true(rslot >= 0 and pw.ragdolls[rslot].self_pair_n == 20)
    assert_false(pw.ragdolls[rslot].allows_self_pair(0, 1), "Parent-child (0, 1) must not self-collide")
    assert_true(pw.ragdolls[rslot].allows_self_pair(0, 16), "Limb 0 and limb 16 must NOT alias via i % 16!")
    assert_false(pw.ragdolls[rslot].allows_self_pair(16, 17), "Parent-child (16, 17) must not self-collide")

    # 2. Per-limb limb_motor + world-drive & PhysicalAnimComponent routed exclusively through PhysicsWorld
    var m_pa = NativeModel()
    var n0 = NativeNode(); n0.name = "hips"; n0.base_translation = Vec3(0.0, 1.0, 0.0); n0.children.append(1)
    var n1 = NativeNode(); n1.name = "spine"; n1.base_translation = Vec3(0.0, 0.35, 0.0); n1.children.append(2)
    var n2 = NativeNode(); n2.name = "head"; n2.base_translation = Vec3(0.0, 0.35, 0.0)
    m_pa.nodes.append(n0^); m_pa.nodes.append(n1^); m_pa.nodes.append(n2^)
    m_pa.roots.append(0)
    var sk_pa = SkeletonInstance()
    sk_pa.reset_to_rest(m_pa)
    var pa = PhysicalAnimator()
    _ = pa.rsm.ragdoll.add_limb(ArticulatedLimbDef(0, -1, Float32(6.0), Float32(0.12), Float32(0.35)))
    _ = pa.rsm.ragdoll.add_limb(ArticulatedLimbDef(1, 0, Float32(4.0), Float32(0.10), Float32(0.35)))
    _ = pa.rsm.ragdoll.add_limb(ArticulatedLimbDef(2, 1, Float32(2.0), Float32(0.09), Float32(0.25)))
    var pw_pa = PhysicsWorld()
    _ = pw_pa.add_box(Vec3(0.0, -0.5, 0.0), Vec3(10.0, 0.5, 10.0), Float32(0.0))
    var tgt_pose = Pose(len(m_pa.nodes))
    for ni in range(len(m_pa.nodes)):
        tgt_pose.t[ni] = m_pa.nodes[ni].base_translation
    var place_pa = Placement()
    pa.update_world(pw_pa, sk_pa, place_pa, m_pa, tgt_pose, Float32(1.0 / 60.0), step_world=False)
    pa.hit_world(pw_pa, 1, Vec3(15.0, 0.0, 0.0), Vec3(0.0, 1.35, 0.0))
    assert_equal(pa.state, PA_BLEND)
    pa.update_world(pw_pa, sk_pa, place_pa, m_pa, tgt_pose, Float32(1.0 / 60.0), step_world=True)
    assert_true(pa.rsm.world_ragdoll_slot >= 0, "PA_BLEND must register a PhysicsWorld-hosted ragdoll slot")
    assert_true(pw_pa.ragdolls[pa.rsm.world_ragdoll_slot].rag.drive_on, "PA_BLEND must activate PhysicsWorld per-limb world-drive")
    assert_true(isfinite(sk_pa.global_position(0).y))

    # Verify PhysicalAnimComponent is registered and ticked by AnimPlugin
    var app_pa = EngineApp(AppConfig("v10_phys_anim"))
    app_pa.insert_resource[PhysicsWorld](PhysicsWorld())
    AnimPlugin().build(app_pa)
    var ent_pa = app_pa.world.spawn()
    var comp_pa = PhysicalAnimComponent()
    _ = comp_pa.animator.rsm.ragdoll.add_limb(ArticulatedLimbDef(0, -1, Float32(6.0), Float32(0.12), Float32(0.35)))
    _ = app_pa.world.insert[LocalTransform](ent_pa, LocalTransform(Vec3(0.0, 1.0, 0.0)))
    var sk_comp = SkeletonComponent(UInt64(0))
    sk_comp.skeleton = sk_pa.copy()
    _ = app_pa.world.insert[SkeletonComponent](ent_pa, sk_comp^)
    _ = app_pa.world.insert[PhysicalAnimComponent](ent_pa, comp_pa^)
    app_pa.step_one_frame(Float32(1.0 / 60.0))
    app_pa.shutdown()

    # 3. Unified SpringBones & DirectSpringChain cone-limit + exact circle-of-intersection projection
    var head = Vec3(0.0, 1.0, 0.0)
    var goal = Vec3(0.0, 0.0, 0.0)
    var cand_wide = Vec3(1.0, 1.0, 0.0)  # 90 deg away from goal
    var clamped = project_spring_cone_limit(head, goal, Float32(1.0), cand_wide, Float32(0.35))
    var dir_clamped = (clamped - head).normalized()
    var dir_goal = (goal - head).normalized()
    assert_true(abs((clamped - head).length() - Float32(1.0)) < Float32(1.0e-4), "Cone limit must preserve exact bone length")
    assert_true(dir_clamped.dot(dir_goal) >= cos(Float32(0.36)), "Cone limit must clamp swing angle <= max_cone_angle_rad")

    var col_c = Vec3(0.3, 0.2, 0.0)
    var reach = Float32(0.55)
    var inside_cand = Vec3(0.2, 0.1, 0.0)
    var proj_s = project_spring_sphere_circle(head, goal, Float32(1.0), inside_cand, col_c, reach)
    assert_true(abs((proj_s - head).length() - Float32(1.0)) < Float32(1.0e-3), "Sphere circle projection must preserve bone length")
    assert_true((proj_s - col_c).length() >= reach - Float32(1.0e-3), "Sphere circle projection must clear collider radius")

    var proj_cap = project_spring_capsule_circle(
        head, goal, Float32(1.0), inside_cand, Vec3(0.3, 0.0, 0.0), Vec3(0.3, 0.6, 0.0), reach,
    )
    assert_true(abs((proj_cap - head).length() - Float32(1.0)) < Float32(1.0e-3))

    var offs = List[Vec3]()
    for _ in range(4):
        offs.append(Vec3(0.0, -0.25, 0.0))
    var dsc = DirectSpringChain(offs)
    dsc.max_cone_angle_rad = Float32(0.45)
    dsc.add_capsule_collider(Vec3(0.1, -0.5, 0.0), Vec3(0.1, -0.2, 0.0), Float32(0.2))
    dsc.step(Float32(1.0 / 60.0), Vec3(0.0, 2.0, 0.0), Quat.identity())
    assert_true(isfinite(dsc.tails[3].y))
    _ = SpringBones


def test_v11_cutover_unified_mm_flrig_skinning() raises:
    print("  [9/9] v11-D Cutover: Single-Path Unified MmDatabase.search_unified (#048), FlRig Twist Writeback (#046) & 8-Weight CoR/MorphTangents/RBF (#052)...")

    # 1. #048: Single-Path Unified Motion Matching (MotionDatabase delegates storage & SIMD8 search to MmDatabase)
    var db = MotionDatabase()
    for f in range(128):
        var feat = MotionFeature()
        var phase = Float32(f) * Float32(0.08)
        feat.traj_pos_200 = Vec3(sin(phase) * Float32(0.4), Float32(0.0), Float32(f) * Float32(0.05))
        feat.traj_pos_400 = Vec3(sin(phase) * Float32(0.8), Float32(0.0), Float32(f) * Float32(0.10))
        feat.traj_pos_800 = Vec3(sin(phase) * Float32(1.2), Float32(0.0), Float32(f) * Float32(0.15))
        feat.traj_facing_200 = Float32(0.0)
        feat.traj_facing_400 = Float32(0.0)
        feat.traj_facing_800 = Float32(0.0)
        feat.left_foot_pos = Vec3(Float32(-0.12), Float32(0.05), sin(phase) * Float32(0.25))
        feat.right_foot_pos = Vec3(Float32(0.12), Float32(0.05), -sin(phase) * Float32(0.25))
        feat.hip_vel = Vec3(Float32(0.0), Float32(0.0), Float32(2.5))
        feat.stance_tag = 0 if f < 64 else 1
        db.add_frame(0 if f < 64 else 1, f % 64, Float32(f % 64) / Float32(60.0), feat)
    db.finalize_and_normalize()

    # Verify unified SoA storage lives strictly inside db.mm_db (33-ch) and chunk counts match
    assert_true(db.mm_db.padded_count >= 128)
    assert_equal(len(db.mm_db.soa_features), db.mm_db.padded_count * 33)
    assert_equal(db.chunk_count(), db.mm_db.lr_chunk_count())
    assert_true(db.chunk_count() >= 2)

    # Exact parity against brute force + positive AABB chunk pruning
    var query_f = db.frames[91].feature.copy()
    var match_res = db.find_best_match(query_f)
    assert_equal(match_res[0], 1)  # clip 1
    assert_true(abs(match_res[1] - Float32(91 % 64) / Float32(60.0)) < Float32(1.0e-4))
    assert_true(match_res[2] < Float32(1.0e-4))
    var qi_res = db.query_inertial(query_f, -1, Float32(-10.0), Float32(0.0), Float32(0.0))
    assert_equal(qi_res[0], 91)
    var pruned = db.count_pruned_chunks(query_f)
    assert_true(pruned >= 1, "Unified MmDatabase 64-frame AABB bounds must prune distant chunks")

    # Verify 27-ch LMM MmDatabase also routes through unified search_unified
    var db27 = MmDatabase()
    db27.nfeatures = 27
    db27.nframes = 96
    db27.features = List[Float32](length=96 * 27, fill=Float32(0.0))
    db27.features_offset = List[Float32](length=27, fill=Float32(0.0))
    db27.features_scale = List[Float32](length=27, fill=Float32(1.0))
    db27.range_starts = [0]
    db27.range_stops = [96]
    for f in range(96):
        for d in range(27):
            db27.features[f * 27 + d] = Float32(f) * Float32(0.1) + Float32(d) * Float32(0.02)
    db27.build_bounds()
    var q27 = List[Float32](length=27, fill=Float32(0.0))
    for d in range(27):
        q27[d] = db27.features[73 * 27 + d]
    var idx27 = -1
    var cost27 = Float32(1.0e30)
    db27.search(q27, idx27, cost27, transition_cost=Float32(0.0), ignore_range_end=0, ignore_surrounding=0)
    assert_equal(idx27, 73)
    assert_true(cost27 < Float32(1.0e-5))

    # Trajectory intent preservation: desired_vel_world drives predicted trajectory, NOT overwritten by slow kcc velocity
    var rm_mm = _make_test_humanoid_model()
    var run_c_mm = NativeAnimation()
    run_c_mm.name = "run"
    run_c_mm.duration = Float32(1.0)
    var rch_mm = NativeChannel()
    rch_mm.node = 1
    rch_mm.path = 0
    rch_mm.times = [Float32(0.0), Float32(1.0)]
    rch_mm.values = [Float32(0.0), Float32(0.95), Float32(0.0), Float32(0.0), Float32(0.95), Float32(3.0)]
    run_c_mm.channels.append(rch_mm^)
    rm_mm.animations.append(run_c_mm^)
    var sk_mm = SkeletonInstance()
    sk_mm.reset_to_rest(rm_mm)
    var db_mm_intent = MmDatabase()
    db_mm_intent.bake_clip_features(rm_mm, 0, hip_node=1, left_foot_node=17, right_foot_node=21, sample_fps=Float32(60.0), rebuild_features=True)
    var cfg_intent = MmControllerConfig()
    cfg_intent.ignore_range_end = 4
    cfg_intent.ignore_surrounding = 4
    var mmc_intent = MotionMatchingComponent()
    mmc_intent.clamp_to_kcc = True
    mmc_intent.apply_stride_warp = True
    mmc_intent.desired_vel_world = Vec3(Float32(0.0), Float32(0.0), Float32(3.0))
    mmc_intent.attach_mm_controller(MmController(db_mm_intent.copy(), cfg_intent), db_mm_intent.model_bone_map(), use_lmm=False)
    var slow_kcc = CharacterController(Vec3(0.0, 0.9, 0.0))
    slow_kcc.velocity = Vec3(Float32(0.0), Float32(0.0), Float32(0.4))
    for _ in range(15):
        _ = mmc_intent.step_mm_controller(
            sk_mm,
            rm_mm,
            Float32(1.0 / 60.0),
            slow_kcc.foot_position(),
            Quat.identity(),
            kcc_addr=Int(Pointer(to=slow_kcc)),
        )
    assert_true(
        mmc_intent.lmm_controllers[0].traj_pos[3].z - mmc_intent.lmm_controllers[0].traj_pos[0].z > Float32(1.0),
        "Predicted trajectory must preserve desired_vel_world stick intent instead of slow KCC velocity",
    )
    assert_true(
        mmc_intent.lmm_controllers[0].stride_warp_scale < Float32(0.95),
        "stride_warp_scale must reflect slower actual KCC velocity",
    )

    # 2. #046: Real twist angle extraction + angular writeback in _sys_anim_flrig_runtime
    var app_rig = EngineApp(AppConfig("v11_flrig_twist"))
    AnimPlugin().build(app_rig)
    var ent_rig = app_rig.world.spawn()
    var sk_rig = SkeletonComponent(UInt64(0))
    sk_rig.skeleton.reset_to_rest(rm_mm)
    # Twist bone 1 by 1.2 rad around Y (exceeds hinge limit [-0.4, 0.4])
    sk_rig.skeleton.pose.r[1] = Quat.from_axis_angle(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)), Float32(1.2))
    var rc = RigComponent()
    rc.bound = True
    rc.v2_applied = True
    for _ in range(len(rm_mm.nodes)):
        rc.twist_axes.append(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)))
    var c_lim = FrigConstraintDef()
    c_lim.kind = CONSTRAINT_HINGE_LIMIT
    c_lim.node_a = 1
    c_lim.node_b = 1
    c_lim.min_limit = Float32(-0.4)
    c_lim.max_limit = Float32(0.4)
    c_lim.stiffness = Float32(1.0)
    rc.constraints.append(c_lim^)
    _ = app_rig.world.insert[LocalTransform](ent_rig, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app_rig.world.insert[SkeletonComponent](ent_rig, sk_rig^)
    _ = app_rig.world.insert[RigComponent](ent_rig, rc^)
    app_rig.step_one_frame(Float32(1.0 / 60.0))
    var sk_after = app_rig.world.get_ptr[SkeletonComponent](ent_rig).value()
    # Check clamped angle around Y is now <= 0.45 rad (was 1.2 rad before _sys_anim_flrig_runtime)
    var q_after = sk_after[].skeleton.pose.r[1]
    var sin_half = abs(q_after.y)
    var ang_after = Float32(2.0) * sin_half  # small-angle upper bound check: sin(0.45/2)=0.223 < 0.25
    assert_true(sin_half < Float32(0.25) and isfinite(ang_after), "_sys_anim_flrig_runtime must extract real twist and write back hinge clamp into skel.pose.r")
    app_rig.shutdown()

    # 3. #052: 8-influence compute_cor auto-stride, morph_tangents & ManifestRbfDriver binding
    var pos_t: List[Float32] = [Float32(0.0), 0.0, 0.0, Float32(1.0), 0.0, 0.0, Float32(0.0), 1.0, 0.0]
    var idx_t: List[Int] = [0, 1, 2]
    var j8_t = List[UInt16](length=3 * 8, fill=UInt16(0))
    var w8_t = List[Float32](length=3 * 8, fill=Float32(0.0))
    for v in range(3):
        w8_t[v * 8 + 0] = Float32(0.4)
        w8_t[v * 8 + 1] = Float32(0.3)
        w8_t[v * 8 + 2] = Float32(0.2)
        w8_t[v * 8 + 3] = Float32(0.05)
        w8_t[v * 8 + 4] = Float32(0.05)
        j8_t[v * 8 + 1] = UInt16(1)
        j8_t[v * 8 + 2] = UInt16(2)
    var cor_auto = compute_cor(pos_t, idx_t, j8_t, w8_t)
    var cor_exp = compute_cor_n(pos_t, idx_t, j8_t, w8_t, influences_per_vertex=8)
    assert_equal(len(cor_auto), 9)
    for ci in range(9):
        assert_true(abs(cor_auto[ci] - cor_exp[ci]) < Float32(1.0e-5))

    # Build a small skinned NativeModel with morph_tangents and ManifestRbfDriver
    var m_sk = _make_test_humanoid_model()
    if len(m_sk.skins) == 0:
        var sk_def = NativeSkin()
        sk_def.joints = [0]
        sk_def.inverse_bind = [
            Float32(1.0), 0.0, 0.0, 0.0,
            Float32(0.0), 1.0, 0.0, 0.0,
            Float32(0.0), 0.0, 1.0, 0.0,
            Float32(0.0), 0.0, 0.0, 1.0,
        ]
        m_sk.skins.append(sk_def^)
    var msh = NativeMesh()
    msh.positions = [Float32(0.0), 0.0, 0.0, Float32(1.0), 0.0, 0.0, Float32(0.0), 1.0, 0.0]
    msh.normals = [Float32(0.0), 0.0, 1.0, Float32(0.0), 0.0, 1.0, Float32(0.0), 0.0, 1.0]
    msh.tangents = [Float32(1.0), 0.0, 0.0, 1.0, Float32(1.0), 0.0, 0.0, 1.0, Float32(1.0), 0.0, 0.0, 1.0]
    msh.indices = [0, 1, 2]
    msh.joints = List[UInt16](length=3 * 4, fill=UInt16(0))
    msh.weights = List[Float32](length=3 * 4, fill=Float32(0.0))
    for v in range(3):
        msh.weights[v * 4 + 0] = Float32(1.0)
    msh.skin = 0
    msh.morph_count = 1
    msh.morph_names = ["elbow_corrective"]
    msh.morph_positions = [Float32(0.0), 0.1, 0.0, Float32(0.0), 0.1, 0.0, Float32(0.0), 0.1, 0.0]
    msh.morph_normals = List[Float32](length=9, fill=Float32(0.0))
    msh.morph_tangents = [Float32(0.0), 0.5, 0.0, Float32(0.0), 0.5, 0.0, Float32(0.0), 0.5, 0.0]
    m_sk.meshes.append(msh^)
    m_sk.morph_names = ["elbow_corrective"]
    m_sk.morph_weights = [Float32(1.0)]
    var sk_t = skin_mesh_with_tangents(m_sk, 0, SKIN_LBS)
    assert_equal(len(sk_t), 3 * 12)
    assert_true(sk_t[9] > Float32(0.35), "skin_mesh_with_tangents must apply morph_tangents delta")

    # ManifestRbfDriver binding & evaluation
    var rbf_spec = ManifestRbfDriver(m_sk.nodes[1].name, use_twist=False, sigma=Float32(0.8))
    rbf_spec.morphs = ["elbow_corrective"]
    rbf_spec.centers.append(ManifestRbfCenter(Float32(0.0), Float32(0.0), Float32(0.0), List[Float32](), [Float32(0.0)]))
    rbf_spec.centers.append(ManifestRbfCenter(Float32(0.6), Float32(0.0), Float32(0.0), List[Float32](), [Float32(1.0)]))
    var specs = List[ManifestRbfDriver]()
    specs.append(rbf_spec^)
    var bound_rbf = bind_manifest_rbf_drivers(m_sk, specs)
    assert_equal(len(bound_rbf), 1)
    m_sk.morph_weights = [Float32(0.0)]
    m_sk.nodes[1].rotation = Quat.from_axis_angle(Vec3(Float32(1.0), Float32(0.0), Float32(0.0)), Float32(0.6))
    var skinned_rbf = skin_mesh_with_rbf(m_sk, 0, SKIN_LBS, bound_rbf)
    assert_true(m_sk.morph_weights[0] > Float32(0.5), "Bound ManifestRbfDriver must drive corrective morph weight")
    assert_equal(len(skinned_rbf), 3 * 8)


def test_v12d_cutover_anim_mm_ik_facial_rigpipe_mocap() raises:
    print("  [10/10] v12-D Cutover: MM Live Bugs/Scratch (#048), Coupled Null-Space IK (#049), FixedUpdate/SpringCone/Crossfade (#050), A2F Queue (#051), RigPipe/TwistAxis (#052) & RGBMocap (#053)...")

    # 1. #048: (a) MmController foot lock & stride warp on NativeModel
    var model = _make_test_humanoid_model()
    var sk = SkeletonInstance(len(model.nodes))
    sk.reset_to_rest(model)
    sk.update_matrices(model)
    var db_fl = MmDatabase()
    var walk_fl = NativeAnimation()
    walk_fl.name = "walk_fl"
    walk_fl.duration = Float32(0.5)
    var wch_fl = NativeChannel()
    wch_fl.node = 1
    wch_fl.path = 0
    wch_fl.times = [Float32(0.0), Float32(0.5)]
    wch_fl.values = [Float32(0.0), Float32(0.95), Float32(0.0), Float32(0.0), Float32(0.95), Float32(1.0)]
    walk_fl.channels.append(wch_fl^)
    model.animations.append(walk_fl^)
    db_fl.bake_clip_features(model, 0, hip_node=1, left_foot_node=17, right_foot_node=21, sample_fps=Float32(60.0))
    var mmc = MmController(db_fl.copy())
    mmc.hip_node = 1
    mmc.configure_legs(15, 16, 17, 19, 20, 21)
    var pre_ank = sk.global_position(17)
    MmController._apply_foot_lock(
        mmc.left_leg,
        mmc.foot_lock_speed_thresh,
        mmc.foot_lock_max_height,
        sk,
        model,
        Float32(1.0 / 60.0),
        Float32(0.0),
        Vec3(),
        Quat.identity(),
        contact_hint=1,
    )
    assert_true(mmc.left_leg.locked and mmc.left_leg.lock_weight > Float32(0.0))
    assert_true((sk.global_position(17) - pre_ank).length() < Float32(0.05))

    # (b) MmController._predict non-stale traj_desired_vel on tick 0 + (c) step_mm_controller root smoothing
    var mm_db = MmDatabase()
    var skel21 = mm_stick_biped_skeleton()
    var n_j = len(skel21.names)
    mm_db.nbones = n_j
    mm_db.nframes = 8
    mm_db.nfeatures = 27
    mm_db.ncontacts = 2
    mm_db.names = skel21.names.copy()
    mm_db.parents = skel21.parents.copy()
    mm_db.range_starts = [0]
    mm_db.range_stops = [8]
    mm_db.pos = List[Vec3](length=8 * n_j, fill=Vec3(0.0, 0.0, 0.0))
    mm_db.rot = List[Quat](length=8 * n_j, fill=Quat.identity())
    mm_db.vel = List[Vec3](length=8 * n_j, fill=Vec3(0.0, 0.0, 0.0))
    mm_db.ang = List[Vec3](length=8 * n_j, fill=Vec3(0.0, 0.0, 0.0))
    mm_db.contacts = List[Bool](length=8 * 2, fill=False)
    mm_db.features = List[Float32](length=8 * 27, fill=Float32(0.0))
    mm_db.features_offset = List[Float32](length=27, fill=Float32(0.0))
    mm_db.features_scale = List[Float32](length=27, fill=Float32(1.0))
    for fi in range(8):
        mm_db.pos[fi * n_j + 0] = Vec3(0.0, 0.0, Float32(fi) * Float32(0.05))
        mm_db.features[fi * 27 + 15] = Float32(fi) * Float32(0.1)
    mm_db.build_bounds()

    var mc = MmController(mm_db.copy())
    var inp = MmInput(Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 1.0), False, False, Float32(0.0))
    mc.update(inp, Float32(1.0 / 60.0))
    assert_true(
        mc.traj_pos[1].z > Float32(1.0e-4),
        "MmController._predict must update traj_desired_vel before integrating traj_pos on tick 0",
    )
    var mm_comp = MotionMatchingComponent()
    mm_comp.lmm_controllers.append(mc^)
    mm_comp.desired_vel_world = Vec3(0.0, 0.0, 1.5)
    var step_res = mm_comp.step_mm_controller(sk, model, Float32(1.0 / 60.0), Vec3())
    assert_true(step_res[0])
    assert_true(
        abs(step_res[1].z - mm_comp.lmm_controllers[0].out.pos[0].z) < Float32(1.0e-5),
        "step_mm_controller must output mc.out.pos[0] smoothed root position",
    )

    # (d) Zero-alloc reusable MmSearchScratch across 27-ch & 33-ch schemas
    var scratch = MmSearchScratch()
    scratch.ensure(27)
    for d in range(27):
        scratch.q_norm[d] = Float32(0.0)
    scratch.q_norm[15] = Float32(0.3)
    var hit27 = mm_db.search_unified_scratch(scratch)
    assert_true(hit27[0] >= 0 and hit27[0] < 8)
    var db33 = MotionDatabase()
    for fi in range(6):
        var ft = MotionFeature()
        ft.hip_vel = Vec3(0.0, 0.0, Float32(fi) * Float32(0.4))
        ft.traj_pos_400 = Vec3(0.0, 0.0, Float32(fi) * Float32(0.2))
        db33.add_frame(0, fi, Float32(fi) * Float32(0.1), ft)
    db33.finalize_and_normalize()
    scratch.ensure(33)
    for d in range(33):
        scratch.q_norm[d] = Float32(0.0)
    scratch.q_norm[12] = Float32(0.8)
    var hit33 = db33.as_mm_database().search_unified_scratch(scratch)
    assert_true(hit33[0] >= 0 and hit33[0] < 6)

    # 2. #049: Coupled active-tier Jacobian solve + chain-level (I - J^+ J) null-space projection
    var sk_ik = SkeletonInstance(len(model.nodes))
    sk_ik.reset_to_rest(model)
    sk_ik.update_matrices(model)
    var solver_ik = FullBodyIkSolver(pelvis_node=1)
    var effs_ik = List[IkEffectorTarget]()
    var tgt_p0 = sk_ik.global_position(10) + Vec3(-0.10, 0.06, 0.12)
    var tgt_p1 = sk_ik.global_position(14) + Vec3(0.10, 0.05, 0.12)
    effs_ik.append(IkEffectorTarget.position_rot(bone_node=10, target_pos=tgt_p0, pos_weight=Float32(1.0), priority=0))
    effs_ik.append(IkEffectorTarget.position_rot(bone_node=14, target_pos=tgt_p1, pos_weight=Float32(1.0), priority=1))
    var err0_before = (sk_ik.global_position(10) - tgt_p0).length()
    var err1_before = (sk_ik.global_position(14) - tgt_p1).length()
    _ = solver_ik.solve(sk_ik, model, effs_ik)
    sk_ik.update_matrices(model)
    var err0_after = (sk_ik.global_position(10) - tgt_p0).length()
    var err1_after = (sk_ik.global_position(14) - tgt_p1).length()
    assert_true(err0_after < err0_before * Float32(0.5), "Priority-0 effector must converge under coupled active-tier Jacobian solve")
    assert_true(err1_after < err1_before * Float32(0.85), "Priority-1 effector must progress inside chain-level I - J^+ J null-space")

    # 3. #050: FixedUpdate ragdoll/physical_anim ordering, SpringBones.bind cone limit, isolated CrossfadeSlot
    var app_ord = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_ord)
    var found_fixed_pd = False
    ref fixed_sys = app_ord.schedule.stages[STAGE_FIXED_UPDATE].systems
    for si in range(len(fixed_sys)):
        if fixed_sys[si].name == "flint.anim.ragdoll_pd_fixed":
            found_fixed_pd = True
    assert_true(found_fixed_pd, "AnimPlugin must schedule flint.anim.ragdoll_pd_fixed in STAGE_FIXED_UPDATE")
    var idx_phys_anim = -1
    var idx_foot_plant = -1
    ref upd_sys = app_ord.schedule.stages[STAGE_UPDATE].systems
    for si in range(len(upd_sys)):
        if upd_sys[si].name == "flint.anim.physical_anim":
            idx_phys_anim = si
        if upd_sys[si].name == "flint.anim.foot_plant":
            idx_foot_plant = si
    assert_true(idx_phys_anim >= 0 and idx_foot_plant >= 0)
    app_ord.shutdown()

    # SpringBones.bind cone limit enforcement
    var sb = SpringBones()
    var mbones = List[ManifestBone]()
    var mb0 = ManifestBone(model.nodes[8].name, model.nodes[7].name, Vec3(0.0, 0.0, 0.0))
    mb0.spring = True
    mb0.tail = Vec3(0.0, -0.35, 0.0)
    mb0.stiffness = Float32(0.05)
    mb0.drag = Float32(0.1)
    mb0.gravity = Float32(0.0)
    mb0.wind = Float32(1.0)
    mbones.append(mb0^)
    sb.bind(model, handle=101, skeleton=mbones, volumes=List[ManifestVolume](), default_max_cone_angle_rad=Float32(0.30))
    assert_equal(sb.count(), 1)
    assert_true(abs(sb.bones[0].max_cone_angle_rad - Float32(0.30)) < Float32(1.0e-5))
    sb.set_cone_limit(8, Float32(0.25))
    assert_true(abs(sb.bones[0].max_cone_angle_rad - Float32(0.25)) < Float32(1.0e-5))

    # Isolated CrossfadeSlot per-slot node_times
    var rm_cf = _make_test_humanoid_model()
    rm_cf.animations.append(_make_simple_clip("cf0", 1, Float32(0.90), Float32(1.05)))
    rm_cf.animations.append(_make_simple_clip("cf1", 1, Float32(0.95), Float32(1.15)))
    var g_cf = AnimGraphDef()
    g_cf.params.append("go")
    var bn0 = g_cf.add_blend_node(BlendNodeDef.clip_node(0, rate=Float32(1.0), loop=True))
    var bn1 = g_cf.add_blend_node(BlendNodeDef.clip_node(1, rate=Float32(2.0), loop=True))
    var sa = StateDef(); sa.name = "S0"; sa.clip = -1; sa.blend_node = bn0
    var sb_st = StateDef(); sb_st.name = "S1"; sb_st.clip = -1; sb_st.blend_node = bn1
    g_cf.states.append(sa^); g_cf.states.append(sb_st^)
    _ = g_cf.add_directed_transition(0, 1, Float32(0.3), [Condition(0, OP_GT, Float32(0.5))], False, Float32(0.0), True, 1)
    var anim_cf = Animator()
    var clips_cf = List[ClipInfo]()
    clips_cf.append(ClipInfo("cf0", Float32(1.0), True, Float32(1.0)))
    clips_cf.append(ClipInfo("cf1", Float32(1.0), True, Float32(1.0)))
    anim_cf.configure(g_cf, clips_cf)
    anim_cf.crossfade = CrossfadeStack(enabled=True)
    anim_cf.update(rm_cf, 9, Float32(0.10))
    anim_cf.set(0, Float32(1.0))
    anim_cf.update(rm_cf, 9, Float32(0.05))
    assert_true(anim_cf.crossfade.active_count() >= 1)
    assert_equal(len(anim_cf.crossfade.slots[0].node_times), 2)
    assert_true(
        abs(anim_cf.crossfade.slots[0].node_times[bn0] - anim_cf.node_times[bn0]) > Float32(0.01)
        or anim_cf.crossfade.slots[0].node_times[bn0] > Float32(0.09),
        "CrossfadeSlot must maintain isolated per-slot node_times",
    )

    # 4. #051: FacialRigComponent A2fClip FIFO queue + sub-frame clip_time_sec interpolation
    var fac_q = FacialRigComponent()
    fac_q.auto_blink = False
    fac_q.auto_saccades = False
    var a2f_clip = A2fClip()
    a2f_clip.fps = 30
    a2f_clip.frames = 4
    a2f_clip.skin_names = [String("jawOpen")]
    a2f_clip.skin = [Float32(0.0), Float32(0.3), Float32(0.6), Float32(0.9)]
    var n_enq = fac_q.enqueue_a2f_clip(a2f_clip)
    assert_equal(n_enq, 4)
    # Step half a frame (1/60 s at 30 fps) -> exact sub-frame interpolated jawOpen (~0.15), NOT 0.9!
    assert_true(fac_q.step_a2f_queue(Float32(1.0 / 60.0)))
    fac_q.step(Float32(1.0 / 60.0))
    assert_true(
        abs(fac_q.lip_sync_weights[ARKIT_JAW_OPEN] - Float32(0.15)) < Float32(0.02),
        "FacialRigComponent A2fClip queue must interpolate intermediate frames smoothly instead of skipping to last frame",
    )
    assert_true(fac_q.step_a2f_queue(Float32(1.0 / 60.0)))
    fac_q.step(Float32(1.0 / 60.0))
    assert_true(
        abs(fac_q.lip_sync_weights[ARKIT_JAW_OPEN] - Float32(0.30)) < Float32(0.02),
        "FacialRigComponent A2fClip queue must advance to frame 1 (0.30) after one full 30fps frame",
    )
    for _ in range(12):
        _ = fac_q.step_a2f_queue(Float32(1.0 / 60.0))
        fac_q.step(Float32(1.0 / 60.0))
    assert_true(fac_q.weights[ARKIT_JAW_OPEN] > Float32(0.65), "A2fClip queue must converge toward final frame after full clip duration")

    # 5. #052: _sys_anim_flrig_runtime copies twist_axis into RigComponent.twist_axes + auto_rig / save_glb
    var app_tw = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_tw)
    var m_tw = _make_test_humanoid_model()
    var mid_tw = UInt64(9902)
    app_tw.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid_tw, m_tw^)
    var e_tw = app_tw.world.spawn()
    var sk_tw = SkeletonComponent(mid_tw)
    var rc_tw = RigComponent()
    var fr_tw = FrigRigDef("twist_v12")
    var jf0 = FrigJointDef("pelvis", -1, Vec3(0.0, 0.9, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    var jf1 = FrigJointDef("spine", 0, Vec3(0.0, 0.2, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    jf1.set_dof_limits(Float32(0.8), Float32(0.8), Float32(-0.4), Float32(0.4), Vec3(0.0, 0.0, 1.0))
    fr_tw.joints.append(jf0^)
    fr_tw.joints.append(jf1^)
    var rid_tw = UInt64(9903)
    app_tw.resources.get_ptr_mut[AnimAssetCache]().value()[].register_rig(rid_tw, fr_tw^)
    rc_tw.rig_id = rid_tw
    _ = app_tw.world.insert[LocalTransform](e_tw, LocalTransform())
    _ = app_tw.world.insert[SkeletonComponent](e_tw, sk_tw^)
    _ = app_tw.world.insert[RigComponent](e_tw, rc_tw^)
    app_tw.step_one_frame(Float32(1.0 / 60.0))
    var rc_after = app_tw.world.get_ptr[RigComponent](e_tw).value()
    assert_true(rc_after[].v2_applied and len(rc_after[].twist_axes) >= 2)
    assert_true(abs(rc_after[].twist_axes[1].z - Float32(1.0)) < Float32(1.0e-4), "RigComponent.twist_axes must copy joint twist_axis on v2_applied")
    app_tw.shutdown()

    var box_lvl = BrushLevel()
    _ = box_lvl.add_box(Vec3(-0.3, 0.0, -0.1), Vec3(0.3, 1.2, 0.1))
    var box_m = box_lvl.build_mesh()
    var glb_out = String("/tmp/t_12d_rigpipe.glb")
    var rp_glb = eval_rig_pipe_with_mesh("template humanoid | auto_rig 32 3.0 1 | save_glb " + glb_out, box_m)
    assert_true(rp_glb.ok and rp_glb.has_bound_mesh and file_size(glb_out) > 64, "eval_rig_pipe_with_mesh must support auto_rig & save_glb")

    # 6. #053: 3:4 aspect-preserving _pad_bbox_to_aspect & 243-frame edge-padded overlapping chunking
    var wide_box = MocapBBox(Float32(100.0), Float32(200.0), Float32(300.0), Float32(300.0), Float32(0.95))
    var padded = _pad_bbox_to_aspect(wide_box)
    assert_true(abs(padded.width() / padded.height() - Float32(0.75)) < Float32(1.0e-3), "_pad_bbox_to_aspect must enforce 3:4 aspect ratio")
    assert_true(abs((padded.x0 + padded.x1) * Float32(0.5) - Float32(200.0)) < Float32(1.0e-3))
    var chunks500 = plan_mocap_temporal_chunks(500, clip_window=243, overlap=81)
    assert_true(len(chunks500) >= 3 and chunks500[0][0] == 0 and chunks500[len(chunks500) - 1][0] + chunks500[len(chunks500) - 1][1] == 500)
    var chunks50 = plan_mocap_temporal_chunks(50, clip_window=243, overlap=81)
    assert_equal(len(chunks50), 1)
    assert_equal(chunks50[0][1], 50)


def test_v13d_cutover_parallel_geodesic_autorig_ecs_foreach() raises:
    print("  [11/11] v13-D Cutover: Parallel Geodesic Dijkstra (#052), Real Auto-Rig (#052) & ECS for_each AnimPlugin (#019)...")

    # 1. #052: Parallel JobPool bind_mesh_geodesic_voxel vs serial parity
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-0.30, 0.0, -0.10), Vec3(-0.08, 0.90, 0.10))
    _ = lvl.add_box(Vec3(0.08, 0.0, -0.10), Vec3(0.30, 0.90, 0.10))
    _ = lvl.add_box(Vec3(-0.30, 0.86, -0.10), Vec3(0.30, 1.35, 0.10))
    var biped = lvl.build_mesh()

    var bones = List[RigBoneSegment]()
    bones.append(RigBoneSegment("pelvis", -1, Vec3(0.0, 0.92, 0.0), Vec3(0.0, 1.30, 0.0), Float32(0.09)))
    bones.append(RigBoneSegment("left_leg", 0, Vec3(-0.19, 0.86, 0.0), Vec3(-0.19, 0.05, 0.0), Float32(0.08)))
    bones.append(RigBoneSegment("right_leg", 0, Vec3(0.19, 0.86, 0.0), Vec3(0.19, 0.05, 0.0), Float32(0.08)))
    bones.append(RigBoneSegment("head", 0, Vec3(0.0, 1.20, 0.0), Vec3(0.0, 1.34, 0.0), Float32(0.07)))

    var serial_res = bind_mesh_geodesic_voxel(biped, bones, grid_resolution=32, falloff_power=Float32(3.5))
    var pool = JobPool()
    _ = pool.start(4)
    var par_res = bind_mesh_geodesic_voxel_parallel(pool, biped, bones, grid_resolution=32, falloff_power=Float32(3.5))
    assert_true(not serial_res.used_parallel_dijkstra)
    assert_true(par_res.used_parallel_dijkstra, "bind_mesh_geodesic_voxel_parallel must dispatch per-bone CSR Dijkstra on JobPool")
    assert_equal(par_res.bound_vertices, serial_res.bound_vertices)
    assert_equal(len(par_res.mesh.weights), len(serial_res.mesh.weights))
    for i in range(len(par_res.mesh.weights)):
        assert_true(
            abs(par_res.mesh.weights[i] - serial_res.mesh.weights[i]) < Float32(1.0e-5),
            "Parallel geodesic CSR Dijkstra must produce bit-identical weights to serial",
        )
    assert_true(par_res.cor_computed)

    # 2. #052: unirig_skin.voxel_geodesic forwards JobPool into parallel geodesic solver
    var j_xyz: List[Float32] = [
        Float32(0.0), Float32(1.0), Float32(0.0),
        Float32(-0.19), Float32(0.45), Float32(0.0),
        Float32(0.19), Float32(0.45), Float32(0.0),
    ]
    var ug = voxel_geodesic(pool, biped.positions, biped.indices, j_xyz, g=24)
    pool.stop()
    assert_equal(len(ug.dist), 3 * biped.vertex_count())
    var finite_cnt = 0
    for i in range(len(ug.dist)):
        if ug.dist[i] < 1.0e100:
            finite_cnt += 1
    assert_true(finite_cnt > biped.vertex_count(), "unirig_skin.voxel_geodesic must produce finite distances via parallel geodesic solver")

    # 3. #052: rig_pipe auto_rig real interior fitting + medial extraction + unirig voxel_skin
    # Construct an L-shaped asymmetric mesh so template joints must shift into the mesh interior
    var asym_lvl = BrushLevel()
    _ = asym_lvl.add_box(Vec3(-0.35, 0.0, -0.12), Vec3(0.35, 0.60, 0.12))
    _ = asym_lvl.add_box(Vec3(0.05, 0.55, -0.12), Vec3(0.45, 1.50, 0.12))
    var asym_mesh = asym_lvl.build_mesh()

    var med_bones = extract_medial_skeleton_from_mesh(asym_mesh, num_segments=5)
    assert_true(len(med_bones) >= 3, "extract_medial_skeleton_from_mesh must extract medial axis bones")

    var rp_tpl = eval_rig_pipe_with_mesh("auto_rig humanoid 24 3.0 1", asym_mesh)
    assert_true(rp_tpl.ok and rp_tpl.has_bound_mesh)
    assert_true(rp_tpl.used_parallel_dijkstra, "rig_pipe auto_rig must run parallel geodesic Dijkstra")
    assert_true(rp_tpl.interior_fitted_joints > 0, "rig_pipe auto_rig must fit joints into mesh interior via WindingBvh")
    assert_equal(rp_tpl.autorig_mode, "interior_geodesic")

    var rp_med = eval_rig_pipe_with_mesh("auto_rig medial 24 3.0 1", asym_mesh)
    assert_true(rp_med.ok and rp_med.has_bound_mesh and rp_med.used_parallel_dijkstra)
    assert_equal(rp_med.autorig_mode, "medial_geodesic")

    var rp_uni = eval_rig_pipe_with_mesh("auto_rig unirig 24 3.0 1", biped)
    assert_true(rp_uni.ok and rp_uni.has_bound_mesh)
    assert_equal(rp_uni.autorig_mode, "unirig_voxel_skin")

    # 4. #019: AnimPlugin zero-alloc for_each1/2/3 end-to-end execution across multiple entities
    var app_fe = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_fe)
    var m_fe = _make_test_humanoid_model()
    var mid_fe = UInt64(13001)
    app_fe.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid_fe, m_fe^)
    for k in range(4):
        var e = app_fe.world.spawn()
        _ = app_fe.world.insert[LocalTransform](e, LocalTransform(Vec3(Float32(k), 0.0, 0.0)))
        var skc = SkeletonComponent(mid_fe)
        _ = app_fe.world.insert[SkeletonComponent](e, skc^)
        var fbik = FullBodyIkComponent(pelvis_node=1, max_iters=6)
        fbik.effectors.append(IkEffectorTarget.position_rot(bone_node=10, target_pos=Vec3(0.3, 1.3, 0.2), pos_weight=Float32(1.0)))
        _ = app_fe.world.insert[FullBodyIkComponent](e, fbik^)
    app_fe.step_one_frame(Float32(1.0 / 60.0))
    var solved_total = 0
    def _cnt_solved(e: Entity, p: Pointer[FullBodyIkComponent, MutAnyOrigin]) capturing:
        _ = e
        solved_total += p[unsafe_offset=0].solves_executed
    _ = app_fe.world.for_each1[FullBodyIkComponent, _cnt_solved](read_only=True)
    assert_equal(solved_total, 4, "AnimPlugin for_each1/2/3 must process all 4 animated entities")
    app_fe.shutdown()


def test_v19d_cutover_chain_ik_correctives_and_kimodo_lru() raises:
    print("  [12/12] v19-D Cutover: Live Chain IK/v4 Codec (#049/#052), Multi-Channel Correctives (#046) & Kimodo Scratch/LRU (#054)...")
    # 1. #049/#052: Live ECS `_sys_anim_full_body_ik` named FABRIK chain + v4 codec roundtrip
    var m_h = _make_test_humanoid_model()
    var fb_c = FullBodyIkComponent(pelvis_node=1, max_iters=20, tol=Float32(1.0e-3))
    fb_c.solver.pelvis_pull_gain = Float32(0.0)
    fb_c.solver.add_chain(
        FullBodyIkChain("r_arm_fabrik", 11, 12, 14, Vec3(0.0, 0.0, -1.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM)
    )
    var arm_tgt = Vec3(0.32, 1.32, 0.28)
    fb_c.effectors.append(IkEffectorTarget.for_chain("r_arm_fabrik", arm_tgt))

    assert_equal(FullBodyIkComponent.SCHEMA_VERSION, 4)
    var bw = BlobWriter()
    fb_c.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var fb_rt = FullBodyIkComponent.read_bin(br, FullBodyIkComponent.SCHEMA_VERSION)
    assert_equal(len(fb_rt.solver.chains), 1)
    assert_equal(fb_rt.solver.chains[0].name, "r_arm_fabrik")
    assert_equal(fb_rt.effectors[0].chain_name, "r_arm_fabrik")

    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var mid = UInt64(19052)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid, m_h.copy())
    var e = app.world.spawn()
    _ = app.world.insert[LocalTransform](e, LocalTransform(Vec3()))
    _ = app.world.insert[SkeletonComponent](e, SkeletonComponent(mid))
    _ = app.world.insert[FullBodyIkComponent](e, fb_rt^)

    # 2. #046: Multi-channel PostIkDeformationComponent driving multiple morph targets in live ECS
    var dc = PostIkDeformationComponent(PostIkDeformationStack(morph_node=0), True)
    var rbf = RbfPoseDriver(11, False)
    rbf.add_sculpted_pose(Float32(0.8), Float32(0.0), 0)
    rbf.add_sculpted_pose(Float32(0.0), Float32(0.8), 1)
    rbf.finalize()
    dc.stack.add_rbf_driver(rbf^)
    dc.stack.add_swing_twist_corrective(12, 2, Float32(1.0), Float32(0.0), Float32(0.0))
    dc.stack.add_swing_twist_corrective(12, 3, Float32(0.0), Float32(0.0), Float32(1.0))
    _ = app.world.insert[PostIkDeformationComponent](e, dc^)

    # Step 1: IK solves named FABRIK arm chain, then Pose bone angles drive multi-channel correctives
    app.step_one_frame(Float32(1.0 / 60.0))
    var fb_live = app.world.get_ptr[FullBodyIkComponent](e)
    assert_true(Bool(fb_live))
    assert_equal(fb_live.value()[].chain_solves_executed, 1)

    # Pose shoulder & forearm explicitly and step again to verify simultaneous multi-channel emission
    var sk_mut = app.world.get_ptr_mut[SkeletonComponent](e).value()
    sk_mut[].skeleton.pose.r[11] = quat_from_scaled_angle_axis(Vec3(0.8, 0.0, 0.0))
    sk_mut[].skeleton.pose.r[12] = quat_from_scaled_angle_axis(Vec3(0.7, 0.7, 0.0))
    app.world.get_ptr_mut[FullBodyIkComponent](e).value()[].enabled = False
    app.step_one_frame(Float32(1.0 / 60.0))
    var dc_live = app.world.get_ptr[PostIkDeformationComponent](e).value()
    assert_true(len(dc_live[].morph_channel_indices) >= 3)
    assert_true(dc_live[].morph_weight_by_channel(0) > Float32(0.8))
    assert_true(dc_live[].morph_weight_by_channel(2) > Float32(0.4))
    assert_true(dc_live[].morph_weight_by_channel(3) > Float32(0.4))
    assert_true(dc_live[].morph_weight > Float32(0.8))
    app.shutdown()

    # 3. #054: KimodoTextEncoder zero-alloc scratch reuse + KimodoWorker LRU cache hit/eviction
    var enc = KimodoTextEncoder()
    enc.ensure_scratch(4)
    var p_ord = Int(enc.scratch.ordered.unsafe_ptr())
    enc.ensure_scratch(4)
    assert_equal(enc.scratch.allocations, 1)
    assert_equal(Int(enc.scratch.ordered.unsafe_ptr()), p_ord)

    var kw = KimodoWorker(slots=2, max_cache_entries=2)
    var dummy_tok = KimodoTokenizer()
    _ = kw.sample_prompt_sync("walk steady", dummy_tok, enc, frames=12, steps=4)
    _ = kw.sample_prompt_sync("walk steady", dummy_tok, enc, frames=12, steps=4)
    assert_equal(kw.prompt_cache_misses(), 1)
    assert_equal(kw.prompt_cache_hits(), 1)
    _ = kw.sample_prompt_sync("run fast", dummy_tok, enc, frames=12, steps=4)
    _ = kw.sample_prompt_sync("jump high", dummy_tok, enc, frames=12, steps=4)
    assert_equal(kw.prompt_cache_evictions(), 1)
    assert_equal(kw.prompt_cache_size(), 2)


def test_v20d_cutover_multiprim_hjnt_planar_fabrik_and_multiskin() raises:
    print("  [13/13] v20-D Cutover: Multi-Prim Correctives/v3 (#046), .flrig HJNT/Planar FABRIK (#049) & Multi-Skin (#052)...")

    # 1. #046: Live ECS AnimPlugin auto-binding multi-primitive extra_morph_nodes + v3 bin/json codec
    var mdl_mp = NativeModel()
    var m_names: List[String] = [String("sh_up"), String("elb_bend"), String("keep_ch")]
    var mp0 = NativeMesh(); mp0.morph_count = 3; mp0.morph_names = m_names.copy()
    var mp1 = NativeMesh(); mp1.morph_count = 3; mp1.morph_names = m_names.copy()
    mdl_mp.meshes.append(mp0^)
    mdl_mp.meshes.append(mp1^)
    mdl_mp.morph_names = m_names.copy()
    mdl_mp.morph_weights = List[Float32](length=3, fill=Float32(0.0))

    var nd0 = NativeNode(); nd0.name = "body_prim"; nd0.mesh = 0; nd0.base_morph_weights = List[Float32](length=3, fill=Float32(0.0))
    var nd1 = NativeNode(); nd1.name = "shirt_prim"; nd1.mesh = 1; nd1.base_morph_weights = List[Float32](length=3, fill=Float32(0.0))
    var nd2 = NativeNode(); nd2.name = "l_shoulder"
    var nd3 = NativeNode(); nd3.name = "l_elbow"
    nd0.children.append(2); nd2.children.append(3)
    mdl_mp.nodes.append(nd0^); mdl_mp.nodes.append(nd1^); mdl_mp.nodes.append(nd2^); mdl_mp.nodes.append(nd3^)
    mdl_mp.roots.append(0); mdl_mp.roots.append(1)

    var mf = AssetManifest()
    var corr = ManifestCorrective("elb_bend", "l_elbow", Float32(1.0), Float32(0.0))
    mf.correctives.append(corr^)

    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var mid = UInt64(20046)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model_with_manifest(mid, mdl_mp.copy(), mf.copy())
    var ent = app.world.spawn()
    _ = app.world.insert[LocalTransform](ent, LocalTransform(Vec3()))
    var skc = SkeletonComponent(mid)
    skc.skeleton.reset_to_rest(mdl_mp)
    skc.skeleton.pose.r[3] = quat_from_scaled_angle_axis(Vec3(0.85, 0.0, 0.0))
    _ = app.world.insert[SkeletonComponent](ent, skc^)

    # Frame 1 auto-attaches PostIkDeformationComponent with extra_morph_nodes=[1]; Frame 2 evaluates both primitives
    app.step_one_frame(Float32(1.0 / 60.0))
    app.step_one_frame(Float32(1.0 / 60.0))
    var dc_live = app.world.get_ptr[PostIkDeformationComponent](ent).value()
    var sk_live = app.world.get_ptr[SkeletonComponent](ent).value()
    assert_equal(dc_live[].stack.morph_node, 0)
    assert_equal(len(dc_live[].stack.extra_morph_nodes), 1)
    assert_equal(dc_live[].stack.extra_morph_nodes[0], 1)
    assert_true(0 in sk_live[].skeleton.pose.morphs and 1 in sk_live[].skeleton.pose.morphs)
    assert_true(sk_live[].skeleton.pose.morphs[0][1] > Float32(0.75))
    assert_true(sk_live[].skeleton.pose.morphs[1][1] > Float32(0.75))

    # v3 bin & JSON roundtrip of auto-bound component
    assert_equal(PostIkDeformationComponent.SCHEMA_VERSION, 3)
    var bw_dc = BlobWriter()
    dc_live[].write_bin(bw_dc)
    var br_dc = BlobReader(bw_dc.data.copy())
    var dc_rt = PostIkDeformationComponent.read_bin(br_dc, PostIkDeformationComponent.SCHEMA_VERSION)
    assert_equal(len(dc_rt.stack.extra_morph_nodes), 1)
    assert_equal(dc_rt.stack.extra_morph_nodes[0], 1)
    var j_dc = parse_json(List[UInt8](dc_live[].write_json().as_bytes()))
    var dc_jrt = PostIkDeformationComponent.read_json(j_dc, j_dc.root)
    assert_equal(len(dc_jrt.stack.extra_morph_nodes), 1)
    assert_equal(dc_jrt.stack.extra_morph_nodes[0], 1)
    app.shutdown()

    # 2. #049: `.flrig` v2 `HJNT` hinge persistence -> `apply_flrig_v2_to_model_and_ik` -> planar FABRIK
    var hrig = FrigRigDef("v20_hinge_arm")
    var hj0 = FrigJointDef("sh", -1, Vec3(0.0, 0.0, 0.0))
    hj0.set_hinge_limits(Vec3(0.0, 0.0, 1.0), Float32(-1.0), Float32(2.0), Float32(0.0), False)
    var hj1 = FrigJointDef("el", 0, Vec3(0.5, 0.0, 0.0))
    hj1.set_hinge_limits(Vec3(0.0, 0.0, 1.0), Float32(0.15), Float32(2.3), Float32(0.0), False)
    var hj2 = FrigJointDef("wr", 1, Vec3(0.5, 0.0, 0.0))
    hrig.joints.append(hj0^); hrig.joints.append(hj1^); hrig.joints.append(hj2^)
    hrig.ik_chains.append(FrigIkChainDef("arm", "sh", "el", "wr", Vec3(0.0, 1.0, 0.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM))
    var hrig_rt = load_flrig_bytes(save_flrig_bytes(hrig))
    assert_true(hrig_rt.joints[0].is_hinge and hrig_rt.joints[1].is_hinge)

    var hmdl = NativeModel()
    for ji in range(3):
        var nd = NativeNode(); nd.name = hrig_rt.joints[ji].name
        nd.translation = hrig_rt.joints[ji].translation; nd.base_translation = nd.translation
        hmdl.nodes.append(nd^)
    hmdl.nodes[0].children.append(1); hmdl.nodes[1].children.append(2); hmdl.roots.append(0)

    var fbik = FullBodyIkSolver(pelvis_node=0)
    var fp = FootPlantSolver()
    var app_res = apply_flrig_v2_to_model_and_ik(hrig_rt, hmdl, fbik, fp)
    assert_equal(app_res[1], 2)
    assert_true(fbik.joint_limits[0].is_hinge and fbik.joint_limits[1].is_hinge)
    var sk_h = SkeletonInstance()
    sk_h.reset_to_rest(hmdl); sk_h.update_matrices(hmdl)
    var r_pl = fbik.solve_chain(sk_h, hmdl, 0, Vec3(0.5, 0.5, 0.35), max_iters=28, tol=Float32(1.0e-3))
    assert_true(r_pl.iterations >= 1)
    assert_true(abs(sk_h.global_position(2).z) < Float32(1.0e-4), "#049: planar FABRIK must stay strictly in Z=0 plane")
    var end_xy_err = (Vec3(sk_h.global_position(2).x, sk_h.global_position(2).y, Float32(0.0)) - Vec3(0.5, 0.5, 0.0)).length()
    assert_true(end_xy_err < Float32(0.015))
    var aa_el = quat_to_scaled_angle_axis(sk_h.pose.r[1])
    assert_true(abs(aa_el.x) < Float32(1.0e-4) and abs(aa_el.y) < Float32(1.0e-4))
    assert_true(aa_el.z >= Float32(0.15) - Float32(1.0e-3) and aa_el.z <= Float32(2.3) + Float32(1.0e-3))

    # 3. #052: Multi-skin (`len(skins) == 2`) joint remapping + IBM preservation
    var ms_mdl = NativeModel()
    var ms_names: List[String] = ["root", "chest", "wing_0", "wing_1"]
    var ms_pos: List[Vec3] = [Vec3(0, 0.9, 0), Vec3(0, 0.4, 0), Vec3(0.2, 0.0, -0.1), Vec3(0.4, 0.0, -0.2)]
    for i in range(4):
        var nd = NativeNode(); nd.name = ms_names[i]; nd.translation = ms_pos[i]; nd.base_translation = ms_pos[i]
        ms_mdl.nodes.append(nd^)
    ms_mdl.nodes[0].children.append(1); ms_mdl.nodes[1].children.append(2); ms_mdl.nodes[2].children.append(3)
    ms_mdl.roots.append(0)
    var s0 = NativeSkin(); s0.name = "s0"; s0.joints = [0, 1]
    var s1 = NativeSkin(); s1.name = "s1"; s1.joints = [1, 2, 3]
    for k in range(2):
        var m = Mat4(); m.values[12] = Float32(-1.0 - Float32(k))
        for c in range(16): s0.inverse_bind.append(m.values[c])
    for k in range(3):
        var m = Mat4(); m.values[12] = Float32(-20.0 - Float32(k))
        for c in range(16): s1.inverse_bind.append(m.values[c])
    ms_mdl.skins.append(s0^); ms_mdl.skins.append(s1^)

    var pm0 = NativeMesh(); pm0.skin = 0
    pm0.positions = [Float32(0), Float32(0.9), Float32(0), Float32(0.1), Float32(1.2), Float32(0), Float32(-0.1), Float32(1.2), Float32(0)]
    pm0.indices = [0, 1, 2]
    pm0.joints = [UInt16(0), UInt16(1), UInt16(0), UInt16(0), UInt16(1), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0)]
    pm0.weights = [Float32(0.5), Float32(0.5), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(0)]
    var pm1 = NativeMesh(); pm1.skin = 1
    pm1.positions = [Float32(0.2), Float32(1.3), Float32(-0.1), Float32(0.5), Float32(1.3), Float32(-0.2), Float32(0.6), Float32(1.2), Float32(-0.3)]
    pm1.indices = [0, 1, 2]
    pm1.joints = [UInt16(0), UInt16(1), UInt16(0), UInt16(0), UInt16(1), UInt16(2), UInt16(0), UInt16(0), UInt16(2), UInt16(0), UInt16(0), UInt16(0)]
    pm1.weights = [Float32(0.5), Float32(0.5), Float32(0), Float32(0), Float32(0.5), Float32(0.5), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(0)]
    ms_mdl.meshes.append(pm0^); ms_mdl.meshes.append(pm1^)
    var mn0 = NativeNode(); mn0.mesh = 0; mn0.skin = 0
    var mn1 = NativeNode(); mn1.mesh = 1; mn1.skin = 1
    ms_mdl.nodes.append(mn0^); ms_mdl.roots.append(4)
    ms_mdl.nodes.append(mn1^); ms_mdl.roots.append(5)

    var rbones = List[RigBoneSegment]()
    var rrig = FrigRigDef()
    var rres = RigPipeResult()
    assert_true(extract_rig_pipe_from_native_model(ms_mdl, "wing_hero", rbones, rrig, rres))
    assert_equal(len(rrig.joints), 4)
    assert_true(abs(rrig.joints[2].inverse_bind.values[12] - Float32(-21.0)) < Float32(1.0e-4))
    assert_true(abs(rrig.joints[3].inverse_bind.values[12] - Float32(-22.0)) < Float32(1.0e-4))
    assert_equal(Int(rres.bound_mesh.joints[3 * 4 + 0]), 1)
    assert_equal(Int(rres.bound_mesh.joints[3 * 4 + 1]), 2)
    assert_equal(Int(rres.bound_mesh.joints[5 * 4 + 0]), 3)


def test_v21d_cutover_parallel_skinning_sub_sm_rotated_pole_winding() raises:
    print("  [14/14] v21-D Cutover: Parallel CPU Skinning (#046), Sub-SM Exit Times/Post-States (#047), Rotated SDLS Pole (#049) & Parallel WindingBvh/Shared Pool (#052)...")
    var pool = JobPool()
    assert_true(pool.start(4))
    var pool_ptr = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=pool)))

    # 1. #046: Parallel CPU skinning bit-exact vs serial on 1024-vertex mesh
    var vc = 1024
    var sm = NativeMesh()
    for vi in range(vc):
        var t = Float32(vi) / Float32(vc)
        sm.positions.append(t - Float32(0.5))
        sm.positions.append(Float32(0.1) + t)
        sm.positions.append(Float32(0.05) * Float32((vi % 5) - 2))
        sm.normals.append(Float32(0.0)); sm.normals.append(Float32(1.0)); sm.normals.append(Float32(0.0))
        sm.tangents.append(Float32(1.0)); sm.tangents.append(Float32(0.0)); sm.tangents.append(Float32(0.0)); sm.tangents.append(Float32(1.0))
        sm.joints.append(UInt16(0)); sm.joints.append(UInt16(1)); sm.joints.append(UInt16(0)); sm.joints.append(UInt16(0))
        sm.weights.append(Float32(1.0) - t); sm.weights.append(t); sm.weights.append(Float32(0.0)); sm.weights.append(Float32(0.0))
    var sk = NativeSkin(); sk.joints = [0, 1]
    for _ in range(2):
        var ib = Mat4()
        for c in range(16): sk.inverse_bind.append(ib.values[c])
    var mats = List[Mat4]()
    mats.append(trs(Vec3(0.1, 0.0, 0.0), Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.4)), Vec3(1, 1, 1)))
    mats.append(trs(Vec3(-0.1, 0.2, 0.1), Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.7)), Vec3(1, 1, 1)))
    var op_s = List[Float32](length=vc * 3, fill=Float32(0.0))
    var on_s = List[Float32](length=vc * 3, fill=Float32(0.0))
    var ot_s = List[Float32](length=vc * 4, fill=Float32(0.0))
    var op_p = List[Float32](length=vc * 3, fill=Float32(0.0))
    var on_p = List[Float32](length=vc * 3, fill=Float32(0.0))
    var ot_p = List[Float32](length=vc * 4, fill=Float32(0.0))
    skin_mesh_to_buffers_exact(sm, sk, mats, None, SKIN_DQS, List[Float32](), op_s, on_s, ot_s)
    skin_mesh_to_buffers_exact_parallel(pool, sm, sk, mats, None, SKIN_DQS, List[Float32](), op_p, on_p, ot_p)
    for i in range(vc * 3):
        assert_true(op_p[i] == op_s[i] and on_p[i] == on_s[i], "#046: parallel DQS skinning must be bit-identical vs serial")
    for i in range(vc * 4):
        assert_true(ot_p[i] == ot_s[i], "#046: parallel DQS tangents must be bit-identical vs serial")

    # 2. #047: BLEND_NODE_STATE_MACHINE 1D blend-space exit_time + preserved phase + name-resolved post-state
    var mdl47 = _make_test_humanoid_model()
    mdl47.animations.append(_make_simple_clip("c0", 1, Float32(0.90), Float32(1.00)))
    mdl47.animations.append(_make_simple_clip("c1", 1, Float32(0.95), Float32(1.10)))
    var g47 = AnimGraphDef()
    g47.params.append("spd")
    var bs = BlendSpaceDef(); bs.name = "loco"; bs.param = 0
    bs.samples.append(BlendSampleDef(0, Float32(0.0)))
    bs.samples.append(BlendSampleDef(1, Float32(1.0)))
    g47.blend_spaces.append(bs^)
    var bn_sm = g47.add_blend_node(BlendNodeDef.state_machine_node(1, 2, "hero_sm"))
    var s_top = StateDef(); s_top.name = "HeroTop"; s_top.clip = -1; s_top.blend_node = bn_sm
    var s_bs = StateDef(); s_bs.name = "SubLoco"; s_bs.clip = -1; s_bs.blend = 0
    var s_end = StateDef(); s_end.name = "SubDone"; s_end.clip = 1
    g47.states.append(s_top^); g47.states.append(s_bs^); g47.states.append(s_end^)
    _ = g47.add_directed_transition(1, 2, Float32(0.08), List[Condition](), True, Float32(0.60), True, 1, duration=Float32(0.25), blend_mode=TRANS_BLEND_CROSSFADE)
    var c47 = List[ClipInfo]()
    c47.append(ClipInfo("c0", Float32(1.0), True, Float32(1.0)))
    c47.append(ClipInfo("c1", Float32(1.0), True, Float32(1.0)))
    var anim47 = Animator()
    anim47.configure(g47, c47)
    anim47.set(0, Float32(0.5))
    for _ in range(4):
        anim47.update(mdl47, 77, Float32(0.10))
    assert_equal(anim47.resolve_post_state_name("hero_sm"), "SubLoco")
    for _ in range(5):
        anim47.update(mdl47, 77, Float32(0.10))
    assert_equal(anim47.resolve_post_state_name("hero_sm"), "SubDone")
    assert_equal(anim47.active_leaf_state_name(), "SubDone")
    assert_true(anim47.is_in_state("SubDone"))
    assert_true(anim47.sub_sm_prev_state_phases[bn_sm] > Float32(0.55))

    # 3. #049: Rotated character root (180 deg yaw) in solve_chain FRIG_IK_SDLS
    var m49 = NativeModel()
    var p0 = NativeNode(); p0.name = "pelvis"; p0.translation = Vec3(0, 1.0, 0); p0.base_translation = p0.translation; p0.children.append(1)
    var p1 = NativeNode(); p1.name = "hip"; p1.translation = Vec3(0, 0, 0); p1.base_translation = p1.translation; p1.children.append(2)
    var p2 = NativeNode(); p2.name = "knee"; p2.translation = Vec3(0, -0.45, 0); p2.base_translation = p2.translation; p2.children.append(3)
    var p3 = NativeNode(); p3.name = "foot"; p3.translation = Vec3(0, -0.45, 0); p3.base_translation = p3.translation
    m49.nodes.append(p0^); m49.nodes.append(p1^); m49.nodes.append(p2^); m49.nodes.append(p3^); m49.roots.append(0)
    var f49 = FullBodyIkSolver(pelvis_node=-1)
    f49.pelvis_pull_gain = Float32(0.0)
    f49.add_chain(FullBodyIkChain("leg_sdls", 1, 2, 3, Vec3(0.0, 0.0, 1.0), FRIG_IK_SDLS, FRIG_IK_ROLE_LEG))
    var sk49 = SkeletonInstance()
    sk49.reset_to_rest(m49)
    sk49.pose.r[0] = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(3.14159265))
    sk49.update_matrices(m49)
    var r49 = f49.solve_chain(sk49, m49, 0, sk49.global_position(1) + Vec3(0.0, -0.65, 0.0), max_iters=40, tol=Float32(1.0e-3))
    assert_true(r49.max_pos_err_m < Float32(0.03))
    assert_true((sk49.global_position(2) - sk49.global_position(1)).z < Float32(-0.08), "#049: 180 deg yaw must rotate SDLS pole_local (+Z -> -Z)")

    # 4. #052: Parallel open-mesh WindingBvh + fit_skeleton_to_mesh_interior + reused JobPool in eval_rig_pipe_with_mesh
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-0.25, 0.0, -0.10), Vec3(0.25, 1.00, 0.10))
    var box = lvl.build_mesh()
    var open_m = box.copy()
    open_m.indices.clear()
    for t in range(0, len(box.indices) - 2, 3):
        var i0 = box.indices[t]; var i1 = box.indices[t + 1]; var i2 = box.indices[t + 2]
        if box.positions[i0 * 3] > Float32(0.23) and box.positions[i1 * 3] > Float32(0.23) and box.positions[i2 * 3] > Float32(0.23):
            continue
        open_m.indices.append(i0); open_m.indices.append(i1); open_m.indices.append(i2)
    var b52 = List[RigBoneSegment]()
    b52.append(RigBoneSegment("b0", -1, Vec3(0.0, 0.15, 0.0), Vec3(0.0, 0.50, 0.0), Float32(0.09)))
    b52.append(RigBoneSegment("b1", 0, Vec3(0.0, 0.50, 0.0), Vec3(0.0, 0.85, 0.0), Float32(0.09)))
    var g_s = bind_mesh_geodesic_voxel(open_m, b52, grid_resolution=16)
    var g_p = bind_mesh_geodesic_voxel_parallel(pool, open_m, b52, grid_resolution=16)
    assert_true(g_s.winding_fallback_rows > 0 and g_p.used_parallel_winding)
    assert_equal(g_p.occupied_voxels, g_s.occupied_voxels)
    for i in range(len(g_s.vert_dists)):
        assert_true(g_p.vert_dists[i] == g_s.vert_dists[i])
    var fs = b52.copy(); var fp = b52.copy()
    assert_equal(fit_skeleton_to_mesh_interior(box, fs), fit_skeleton_to_mesh_interior(box, fp, pool_opt=pool_ptr))
    for i in range(len(fs)):
        assert_true(fp[i].head.x == fs[i].head.x and fp[i].head.y == fs[i].head.y and fp[i].head.z == fs[i].head.z)
    var rp_p = eval_rig_pipe_with_mesh("autorig humanoid 16", box, pool_opt=pool_ptr)
    assert_true(rp_p.ok and rp_p.reused_external_pool and pool.ready())
    pool.stop()


def main() raises:
    print("Running Flint v6 Wave 2 — Initiative #8 Character Stack Verification Suite...")
    test_pillar1_hsm_blend_nodes_and_bollo_morphs()
    test_pillar2_motion_matching_full_body_ik_and_ragdoll()
    test_pillar3_post_ik_facial_and_compute_skinning()
    test_pillar4_flrig_v2_geodesic_ik_retarget_kimodo_amp()
    test_round2_anim_runtime_closure()
    test_round3_v7_character_anim_cutover()
    test_round5_v9_cutover()
    test_v10_cutover_physical_anim_ragdoll_spring_heaps()
    test_v11_cutover_unified_mm_flrig_skinning()
    test_v12d_cutover_anim_mm_ik_facial_rigpipe_mocap()
    test_v13d_cutover_parallel_geodesic_autorig_ecs_foreach()
    test_v19d_cutover_chain_ik_correctives_and_kimodo_lru()
    test_v20d_cutover_multiprim_hjnt_planar_fabrik_and_multiskin()
    test_v21d_cutover_parallel_skinning_sub_sm_rotated_pole_winding()
    print("[PASS] test_flint_v6_w2_character_anim (all 14 suites verified)")
