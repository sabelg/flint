"""Flint v5 v14-D Character Animation, Rig-Pipe, RGBMocap, Kimodo & Motion Matching Regression Suite.

Covers all 4 v14-D workstreams with zero external checkpoints:
  1. #052 Rig-Pipe `NativeSkin` GLB roundtrip (`skins`, `inverse_bind`, `mesh_nd.skin == 0`),
     UniRig ONNX path (`unirig_skel_encoder.onnx`), `voxel_skin` CoR/Extra4 hygiene,
     `autorig mia` / `autorig geodesic`, and `rig_pipe_spec()` documentation.
  2. #053 Consolidated public `soma_rest_local` in `flint.anim.retarget_ik` (imported by
     `soma_retarget`), multi-frame multi-person `track_person_boxes` + `selected_track_id`
     switching + occlusion interpolation + `bbox_from_keypoints_2d`, and `MocapStudioState`
     `selected_track_id` & configurable `max_frames` (no 120-frame cap).
  3. #054 Hoisted loop-invariant conditioning tensors in `Kimodo.sample_conditioned` verified
     deterministically end-to-end against a real synthetic multi-step ONNX denoiser graph.
  4. #047-#050 `MmController` `query_stance` preservation, `clamp_to_kcc` inertialized root
     offset preservation, `AnimPlugin` schedule ordering (`flrig_v2_runtime` before
     `foot_plant` / `full_body_ik` / `specialized_ik`), and `for_each1` facial rig update.
"""
from std.ffi import external_call
from std.math import abs, isfinite
from std.testing import assert_equal, assert_true

from flint.anim.animator import Animator
from flint.anim.apparel_transfer import TransferConfig, morph_distance_attenuation, transfer_skin_weights
from flint.anim.correctives import PostIkDeformationStack, RbfPoseDriver
from flint.anim.facial import (
    ARKIT_JAW_OPEN,
    Audio2FaceResource,
    FacialRigComponent,
    VoiceMorphStream,
)
from flint.anim.flanim_ecs import load_flanim_bytes, save_flanim_bytes
from flint.anim.flrig import (
    FRIG_FOURCC,
    FRIG_HINGE_JOINTS_FOURCC,
    FRIG_IK_FABRIK,
    FRIG_IK_FULL_BODY,
    FRIG_IK_ROLE_ARM,
    FRIG_IK_ROLE_AUTO,
    FRIG_IK_ROLE_LEG,
    FRIG_IK_ROLE_SPINE,
    FRIG_IK_ROLE_TAIL,
    FRIG_IK_SDLS,
    FRIG_IK_TWO_BONE,
    FrigIkChainDef,
    FrigJointDef,
    FrigRigDef,
    apply_flrig_v2_to_model_and_ik,
    load_flrig_bytes,
    save_flrig_bytes,
)
from flint.anim.inertialize import quat_from_scaled_angle_axis, quat_to_scaled_angle_axis
from flint.anim.geodesic_rig import (
    RigBoneSegment,
    bind_mesh_geodesic_voxel,
    bind_mesh_geodesic_voxel_parallel,
    extract_medial_skeleton_from_mesh,
    fit_skeleton_to_mesh_interior,
)
from flint.anim.graph import (
    AnimGraphDef,
    BlendNodeDef,
    BlendSample2DDef,
    BlendSampleDef,
    BlendSpace2DDef,
    BlendSpaceDef,
    Condition,
    LayerDef,
    MaskDef,
    OP_GE,
    OP_GT,
    OP_LT,
    ROOT_EXTRACT,
    StateDef,
    TRANS_BLEND_CROSSFADE,
    TransitionDef,
    parse_anim_graph,
)
from flint.anim.jacobian_ik import (
    FullBodyIkChain,
    FullBodyIkSolver,
    IkEffectorTarget,
    JointConeLimit,
    clamp_swing_twist_cone,
    solve_ik_fabrik,
)
from flint.anim.procedural import FootPlantSolver
from flint.anim.mm_controller import MmController, MmControllerConfig, MmInput, mm_stick_biped_model, mm_stick_biped_skeleton
from flint.anim.mm_database import MmDatabase, MmDatabaseBuilder
from flint.anim.mocap_types import (
    MbClip,
    MbVec3,
    MocapBBox,
    soma77_skeleton,
)
from flint.anim.motion_matching import (
    MotionDatabase,
    MotionMatchingComponent,
    STANCE_GROUND,
    STANCE_MELEE,
)
from flint.anim.physical_anim import PA_BLEND
from flint.anim.plugin import (
    AnimAssetCache,
    AnimPlugin,
    AnimatorComponent,
    FullBodyIkComponent,
    ModularApparelComponent,
    PhysicalAnimComponent,
    PostIkDeformationComponent,
    RigComponent,
    SecondaryMotionComponent,
    SkeletonComponent,
    TwoHandGripComponent,
    register_anim_codecs,
    register_anim_components,
)
from flint.anim.pose import SkeletonInstance
from flint.anim.ragdoll import ArticulatedLimbDef
from flint.anim.retarget import RetargetClip
from flint.anim.retarget_ik import JointLimit, limit_rotation, soma_rest_local
from flint.anim.rig_pipe import (
    RigPipeResult,
    _auto_generate_reeb_ik_chains,
    auto_generate_humanoid_ik_chains,
    autorig_mesh_to_flrig,
    bind_mesh_to_flrig,
    calibrate_anatomical_dof_limits,
    eval_rig_pipe,
    eval_rig_pipe_with_mesh,
    extract_rig_pipe_from_native_model,
    rig_pipe_spec,
    ur_skeleton_to_flrig,
)
from flint.anim.skinning import (
    PALETTE_FLOATS,
    SKIN_COR,
    SKIN_DQS,
    SKIN_LBS,
    SkinDraw,
    fill_palette,
    skin_mesh,
    skin_mesh_n,
    skin_mesh_position_exact,
    skin_mesh_to_buffers_exact,
    skin_mesh_to_buffers_exact_parallel,
    skin_mesh_vertex_exact,
    skin_mesh_with_tangents,
)
from flint.anim.soma_retarget import retarget_soma, retarget_soma_unified
from flint.anim.spring_bones import DirectSpringChain, SpringBones
from flint.anim.sync import ClipInfo
from flint.app.engine_app import AppConfig, EngineApp, STAGE_UPDATE
from flint.assets.glb_native import parse_native_glb
from flint.assets.glb_writer import encode_native_glb
from flint.assets.json import parse_json
from flint.assets.manifest import (
    AssetManifest,
    ManifestBone,
    ManifestCorrective,
    ManifestRbfCenter,
    ManifestRbfDriver,
    ManifestVolume,
)
from flint.assets.model import (
    NativeAnimation,
    NativeChannel,
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
)
from flint.core.detmath import PI as _PI
from flint.core.ik import fabrik_constrained
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Mat4, trs, trs
from flint.ecs.world import Entity
from flint.ml.kimodo import (
    KIMODO_FEATURES,
    Kimodo,
    KimodoConditioner,
)
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.make_it_animatable import MIA_JOINTS, add_skeleton as mia_add_skeleton
from flint.ml.neural_motion_bridge import KimodoWorker
from flint.ml.onnx import OnnxModel
from flint.ml.rgbmocap import (
    bbox_from_keypoints_2d,
    resolve_selected_track,
    select_track_boxes_for_frames,
    track_person_boxes,
)
from flint.ml.tensor import DT_F32, DT_I64
from flint.ml.unirig import UrSkeleton, UrVec3
from flint.ml.unirig_rig import bake_native_model, skin_baked_model, top_influences
from flint.physics.character import CharacterController
from flint.physics.plugin import PhysicsPlugin
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform
from flint.platform.input import InputState
from flint.platform.os import file_size, read_bytes, remove_file, write_bytes
from flint.procedural.brush_level import BrushLevel
from flint.render.plugin import (
    MeshRendererComponent,
    RenderPluginStateResource,
    extract_scene_meshes,
    register_render_components,
)
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, RenderWorld, ScalableRenderer
from flint.studio.mocap_panel import MocapStudioState, draw_mocap_panel
from flint.ui.context import UI_ANIM_INSTANT, UiContext
from flint.ui.flexbox_dock import RectF
from flint.ui.theme import StudioTheme


def _make_biped_mesh() -> NativeMesh:
    var lvl = BrushLevel()
    _ = lvl.add_box(Vec3(-0.30, 0.0, -0.10), Vec3(-0.06, 0.94, 0.10))
    _ = lvl.add_box(Vec3(0.06, 0.0, -0.10), Vec3(0.30, 0.94, 0.10))
    _ = lvl.add_box(Vec3(-0.30, 0.88, -0.12), Vec3(0.30, 1.48, 0.12))
    _ = lvl.add_box(Vec3(-0.12, 1.46, -0.11), Vec3(0.12, 1.74, 0.11))
    _ = lvl.add_box(Vec3(-0.66, 1.28, -0.07), Vec3(-0.26, 1.46, 0.07))
    _ = lvl.add_box(Vec3(0.26, 1.28, -0.07), Vec3(0.66, 1.46, 0.07))
    return lvl.build_mesh()


# ---------------------------------------------------------------------------
# 1. #052 Rig-Pipe NativeSkin GLB Export, CoR/Extra4 Hygiene & autorig mia
# ---------------------------------------------------------------------------


def test_rig_pipe_native_skin_glb_and_hygiene() raises:
    print("  [1/4] #052 Rig-Pipe NativeSkin GLB roundtrip, CoR/Extra4 hygiene, autorig mia & spec...")

    # (a) rig_pipe_spec documents load_glb, autorig (unirig, mia, geodesic), and save_glb
    var spec = rig_pipe_spec()
    assert_true(spec.find("load_glb").or_else(-1) >= 0, "rig_pipe_spec must document load_glb")
    assert_true(spec.find("autorig").or_else(-1) >= 0, "rig_pipe_spec must document autorig")
    assert_true(spec.find("unirig").or_else(-1) >= 0, "rig_pipe_spec must document autorig unirig")
    assert_true(spec.find("mia").or_else(-1) >= 0, "rig_pipe_spec must document autorig mia")
    assert_true(spec.find("geodesic").or_else(-1) >= 0, "rig_pipe_spec must document autorig geodesic")
    assert_true(spec.find("save_glb").or_else(-1) >= 0, "rig_pipe_spec must document save_glb")

    # (b) save_glb emits real NativeSkin + inverse_bind + mesh_nd.skin == 0 + skeleton hierarchy
    var biped = _make_biped_mesh()
    var pid = Int(external_call["getpid", Int32]())
    var glb_path = "/tmp/flint_v14d_rigpipe_skin_" + String(pid) + ".glb"
    var rp = eval_rig_pipe_with_mesh(
        "template humanoid | bind_geodesic 24 | build_flrig humanoid_v14 | save_glb " + glb_path,
        biped,
    )
    assert_true(rp.ok, "rig_pipe save_glb pipeline must succeed")
    assert_true(rp.has_bound_mesh and rp.has_flrig)
    assert_true(file_size(glb_path) > 128, "exported GLB must be non-empty")

    var glb_bytes = read_bytes(glb_path)
    _ = remove_file(glb_path)
    var loaded = parse_native_glb(glb_bytes)
    assert_equal(len(loaded.skins), 1, "save_glb must emit a real NativeSkin")
    var nj = len(rp.rig.joints)
    assert_equal(len(loaded.skins[0].joints), nj, "NativeSkin joint count must match compiled rig")
    assert_equal(
        len(loaded.skins[0].inverse_bind),
        nj * 16,
        "NativeSkin must contain 16 floats per joint inverse_bind matrix",
    )
    assert_equal(len(loaded.meshes), 1)
    assert_equal(loaded.meshes[0].skin, 0, "loaded mesh must reference skin 0")

    # Verify mesh node carries skin == 0 and joint nodes form valid hierarchy with exact W * IBM == I
    var found_mesh_nd = False
    for ni in range(len(loaded.nodes)):
        if loaded.nodes[ni].mesh == 0:
            found_mesh_nd = True
            assert_equal(loaded.nodes[ni].skin, 0, "mesh_nd.skin must be 0 in exported GLB")
    assert_true(found_mesh_nd, "exported GLB must contain RigPipeMesh node")

    var gxf = loaded.global_transforms()
    for ji in range(nj):
        var jnode = loaded.skins[0].joints[ji]
        assert_true(jnode >= 0 and jnode < len(loaded.nodes))
        var ib = Mat4()
        for c in range(16):
            ib.values[c] = loaded.skins[0].inverse_bind[ji * 16 + c]
        var prod = gxf[jnode].multiply(ib)
        for r in range(4):
            for c in range(4):
                var expect = Float32(1.0) if r == c else Float32(0.0)
                assert_true(
                    abs(prod.values[c * 4 + r] - expect) < Float32(1.0e-3),
                    "W_rest * IBM must equal identity for joint " + String(ji),
                )

    # (c) voxel_skin fallback replaces stale joints_extra/weights_extra with normalized 8-inf weights and recomputes CoR
    var stale_mesh = biped.copy()
    var vc = stale_mesh.vertex_count()
    stale_mesh.joints_extra = List[UInt16](length=vc * 4, fill=UInt16(7))
    stale_mesh.weights_extra = List[Float32](length=vc * 4, fill=Float32(0.25))
    stale_mesh.centers = List[Float32](length=vc * 3, fill=Float32(999.0))
    var rp_uni = eval_rig_pipe_with_mesh("autorig unirig /tmp/no_such_unirig_v14d 20", stale_mesh)
    assert_true(rp_uni.ok and rp_uni.has_bound_mesh)
    assert_equal(rp_uni.autorig_mode, "unirig_voxel_skin")
    var has_ex = rp_uni.bound_mesh.has_extra_influences()
    assert_true(
        len(rp_uni.bound_mesh.joints_extra) == 0 or len(rp_uni.bound_mesh.joints_extra) == vc * 4,
        "voxel_skin extra influences must be empty or full vc*4",
    )
    for vi in range(vc):
        var wsum = Float32(0.0)
        for k in range(4):
            wsum += rp_uni.bound_mesh.weights[vi * 4 + k]
            if has_ex:
                wsum += rp_uni.bound_mesh.weights_extra[vi * 4 + k]
        assert_true(abs(wsum - Float32(1.0)) < Float32(1.0e-3), "voxel_skin 8-inf weights must normalize to 1.0")
    assert_true(rp_uni.cor_computed, "voxel_skin fallback must recompute CoR centers")
    assert_equal(len(rp_uni.bound_mesh.centers), vc * 3)
    var max_cor = Float32(0.0)
    for ci in range(len(rp_uni.bound_mesh.centers)):
        assert_true(isfinite(rp_uni.bound_mesh.centers[ci]))
        var a = abs(rp_uni.bound_mesh.centers[ci])
        if a > max_cor:
            max_cor = a
    assert_true(max_cor < Float32(50.0), "recomputed CoR centers must replace stale 999.0 sentinel")

    # (d) autorig mia <missing_dir> & autorig geodesic execute cleanly without error
    var rp_mia = eval_rig_pipe_with_mesh("autorig mia /tmp/no_such_mia_v14d 20", biped)
    assert_true(rp_mia.ok and rp_mia.has_bound_mesh and rp_mia.has_flrig)
    assert_equal(rp_mia.autorig_mode, "mia_fallback_geodesic")
    var rp_geo = eval_rig_pipe_with_mesh("autorig geodesic 20", biped)
    assert_true(rp_geo.ok and rp_geo.has_bound_mesh and rp_geo.has_flrig)
    assert_equal(rp_geo.autorig_mode, "interior_geodesic")

    # (e) bind_mesh_geodesic_voxel clears stale extra influences when re-skinning with <= 4 bones
    var bones3 = List[RigBoneSegment]()
    bones3.append(RigBoneSegment("b0", -1, Vec3(0.0, 0.2, 0.0), Vec3(0.0, 0.7, 0.0), Float32(0.1)))
    bones3.append(RigBoneSegment("b1", 0, Vec3(0.0, 0.7, 0.0), Vec3(0.0, 1.2, 0.0), Float32(0.1)))
    bones3.append(RigBoneSegment("b2", 1, Vec3(0.0, 1.2, 0.0), Vec3(0.0, 1.7, 0.0), Float32(0.1)))
    var rebind3 = bind_mesh_geodesic_voxel(stale_mesh, bones3, grid_resolution=16)
    assert_equal(len(rebind3.mesh.joints_extra), 0)
    assert_equal(len(rebind3.mesh.weights_extra), 0)
    assert_true(rebind3.cor_computed)


# ---------------------------------------------------------------------------
# 2. #053 Consolidated soma_rest_local & Multi-Person RGBMocap Tracking
# ---------------------------------------------------------------------------


def test_soma_rest_local_and_multiperson_rgbmocap_tracking() raises:
    print("  [2/4] #053 soma_rest_local consolidation, multi-person track switching & MocapStudioState...")

    # (a) Public soma_rest_local in flint.anim.retarget_ik produces non-identity T-pose orientations for SOMA-77
    var sk77 = soma77_skeleton()
    var rest77 = soma_rest_local(sk77)
    assert_equal(len(rest77), 77)
    var non_ident = 0
    for j in range(len(rest77)):
        if abs(rest77[j].q.w) < Float32(0.999):
            non_ident += 1
    assert_true(non_ident > 10, "soma_rest_local must apply SOMA-77 T-pose orientations")

    # Verify soma_retarget imports and executes cleanly using consolidated soma_rest_local
    var clip = MbClip()
    clip.skeleton = sk77.copy()
    clip.sample_rate = Float32(30.0)
    for f in range(4):
        var fr = rest77.copy()
        fr[0].p = MbVec3(Float32(0.0), Float32(0.95), Float32(f) * Float32(0.05))
        clip.frames.append(fr^)
    # Build minimal Mixamo target model for both retarget_soma & retarget_soma_unified
    var mix = NativeModel()
    var skin = NativeSkin()
    var names_mix: List[String] = [
        "Hips", "Spine", "Spine1", "Spine2", "Neck", "Head",
        "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
        "LeftUpLeg", "LeftLeg", "LeftFoot", "LeftToeBase",
        "RightShoulder", "RightArm", "RightForeArm", "RightHand",
        "RightUpLeg", "RightLeg", "RightFoot", "RightToeBase",
    ]
    var pars_mix: List[Int] = [
        -1, 0, 1, 2, 3, 4,
        3, 6, 7, 8,
        0, 10, 11, 12,
        3, 14, 15, 16,
        0, 18, 19, 20,
    ]
    var offs_mix: List[Vec3] = [
        Vec3(0.0, 0.95, 0.0), Vec3(0.0, 0.12, 0.0), Vec3(0.0, 0.14, 0.0), Vec3(0.0, 0.16, 0.0),
        Vec3(0.0, 0.15, 0.0), Vec3(0.0, 0.12, 0.0),
        Vec3(0.08, 0.12, 0.0), Vec3(0.12, 0.0, 0.0), Vec3(0.28, 0.0, 0.0), Vec3(0.25, 0.0, 0.0),
        Vec3(0.10, -0.05, 0.0), Vec3(0.0, -0.42, 0.0), Vec3(0.0, -0.42, 0.0), Vec3(0.0, -0.06, 0.12),
        Vec3(-0.08, 0.12, 0.0), Vec3(-0.12, 0.0, 0.0), Vec3(-0.28, 0.0, 0.0), Vec3(-0.25, 0.0, 0.0),
        Vec3(-0.10, -0.05, 0.0), Vec3(0.0, -0.42, 0.0), Vec3(0.0, -0.42, 0.0), Vec3(0.0, -0.06, 0.12),
    ]
    for i in range(len(names_mix)):
        var nd = NativeNode()
        nd.name = "mixamorig:" + names_mix[i]
        nd.translation = offs_mix[i]
        nd.base_translation = offs_mix[i]
        nd.scale = Vec3(1.0, 1.0, 1.0)
        nd.base_scale = Vec3(1.0, 1.0, 1.0)
        mix.nodes.append(nd^)
        skin.joints.append(i)
        var ib = Mat4()
        for c in range(16):
            skin.inverse_bind.append(ib.values[c])
    for i in range(len(pars_mix)):
        if pars_mix[i] >= 0:
            mix.nodes[pars_mix[i]].children.append(i)
        else:
            mix.roots.append(i)
    mix.skins.append(skin^)
    var anim_fk = retarget_soma(clip, mix)
    assert_true(len(anim_fk.channels) > 20, "retarget_soma using shared soma_rest_local must emit channels")
    var res_ik = retarget_soma_unified(clip, mix)
    assert_equal(len(res_ik.clip.root), 4, "retarget_soma_unified must retarget all 4 frames")

    # (b) Multi-frame multi-person bbox tracking + selected_track_id switching + occlusion interpolation
    var nf = 10
    var dets = List[List[MocapBBox]](capacity=nf)
    for f in range(nf):
        var fd = List[MocapBBox]()
        # Person #1 (left side, present on all 10 frames, moving right)
        var p1_x = Float32(100.0) + Float32(f) * Float32(10.0)
        fd.append(MocapBBox(p1_x, Float32(80.0), p1_x + Float32(120.0), Float32(420.0), Float32(0.92)))
        # Person #2 (right side, occluded on frames 4 and 5, moving left)
        if f != 4 and f != 5:
            var p2_x = Float32(900.0) - Float32(f) * Float32(12.0)
            fd.append(MocapBBox(p2_x, Float32(100.0), p2_x + Float32(110.0), Float32(440.0), Float32(0.84)))
        dets.append(fd^)

    var tracks = track_person_boxes(dets, iou_threshold=Float32(0.30), max_missed_frames=4)
    assert_equal(len(tracks), 2, "must link two persistent person tracks across occlusion")
    assert_true(tracks[0].active and not tracks[1].active, "primary track #1 must be active by default")

    # Default selected_track_id = -1 auto-selects primary track #1
    var fallback = MocapBBox(Float32(0.0), Float32(0.0), Float32(100.0), Float32(100.0), Float32(1.0))
    var sel_auto = select_track_boxes_for_frames(tracks, nf, -1, fallback)
    assert_equal(sel_auto[0], 1)
    assert_equal(len(sel_auto[1]), nf)
    assert_true(abs(sel_auto[1][0].x0 - Float32(100.0)) < Float32(1.0e-3))
    assert_true(abs(sel_auto[1][9].x0 - Float32(190.0)) < Float32(1.0e-3))

    # Switch to selected_track_id = 2 -> activates track #2 and interpolates occluded frames 4 & 5
    var tid_sw = resolve_selected_track(tracks, 2)
    assert_equal(tid_sw, 2)
    assert_true(not tracks[0].active and tracks[1].active, "selected_track_id=2 must activate Person #2")
    var sel_p2 = select_track_boxes_for_frames(tracks, nf, 2, fallback)
    assert_equal(sel_p2[0], 2)
    assert_equal(len(sel_p2[1]), nf)
    # Frame 3 x0 = 900 - 36 = 864, frame 6 x0 = 900 - 72 = 828 -> frame 4 interp = 852, frame 5 = 840
    assert_true(abs(sel_p2[1][4].x0 - Float32(852.0)) < Float32(0.5), "occluded frame 4 must interpolate")
    assert_true(abs(sel_p2[1][5].x0 - Float32(840.0)) < Float32(0.5), "occluded frame 5 must interpolate")

    # (c) Keypoint-derived bounding-box propagation across frames into track_person_boxes
    var kp_dets = List[List[MocapBBox]](capacity=5)
    var cur_b = MocapBBox(Float32(200.0), Float32(100.0), Float32(400.0), Float32(500.0), Float32(1.0))
    for f in range(5):
        var kps = List[Float32](length=51, fill=Float32(0.0))
        var cx = Float32(300.0) + Float32(f) * Float32(14.0)
        for j in range(17):
            kps[j * 3 + 0] = cx + Float32((j % 3) - 1) * Float32(30.0)
            kps[j * 3 + 1] = Float32(140.0) + Float32(j) * Float32(20.0)
            kps[j * 3 + 2] = Float32(0.90)
        cur_b = bbox_from_keypoints_2d(kps, 1280, 720, cur_b)
        var fd = List[MocapBBox](capacity=1)
        fd.append(cur_b)
        kp_dets.append(fd^)
    var kp_tracks = track_person_boxes(kp_dets, iou_threshold=Float32(0.15), max_missed_frames=8)
    assert_equal(len(kp_tracks), 1)
    assert_equal(len(kp_tracks[0].frames), 5)
    assert_true(kp_tracks[0].boxes[4].x0 > kp_tracks[0].boxes[0].x0 + Float32(40.0))

    # (d) MocapStudioState exposes selected_track_id & configurable max_frames (no 120 ceiling)
    var st = MocapStudioState()
    assert_equal(st.selected_track_id, -1, "default selected_track_id must be -1 (auto)")
    assert_equal(st.max_frames, 0, "default max_frames must be 0 (unlimited)")
    assert_equal(st.effective_max_frames(), 0)
    st.max_frames = 500
    assert_equal(st.effective_max_frames(), 500, "max_frames must support >120 frames with no cap")
    st.init_default("/tmp/no_such_mocap_cache_v14d")
    st.select_track(2)
    assert_equal(st.selected_track_id, 2)
    assert_equal(st.clean_take.selected_track_id, 2)
    # Deterministic panel rendering with the new Max Frames selector
    var ui = UiContext()
    ui.dock_style_v2 = True
    ui.set_anim_mode(UI_ANIM_INSTANT)
    var theme = StudioTheme.flint_obsidian()
    ui.set_studio_theme(theme.copy())
    var inp = InputState()
    var pr = RectF(940.0, 32.0, 340.0, 688.0)
    var c0 = 0
    var c1 = 0
    for k in range(2):
        inp.begin_frame()
        inp.move_mouse(10.0, 10.0)
        ui.begin_frame(inp, 1280.0, 720.0)
        _ = draw_mocap_panel(ui, st, pr, theme)
        ui.end_frame()
        if k == 0:
            c0 = ui.draw_list.count()
        else:
            c1 = ui.draw_list.count()
    assert_true(c0 > 100 and c0 == c1, "draw_mocap_panel must remain deterministic under UI_ANIM_INSTANT")


# ---------------------------------------------------------------------------
# 3. #054 Hoisted Loop-Invariant Conditioning Tensors in Kimodo.sample_conditioned
# ---------------------------------------------------------------------------


def _pb_varint(mut out: List[UInt8], var v: Int):
    while True:
        var b = UInt8(v & 0x7F)
        v >>= 7
        if v > 0:
            out.append(b | UInt8(0x80))
        else:
            out.append(b)
            break


def _pb_bytes(mut out: List[UInt8], field: Int, payload: List[UInt8]):
    _pb_varint(out, (field << 3) | 2)
    _pb_varint(out, len(payload))
    for b in payload:
        out.append(b)


def _pb_str(mut out: List[UInt8], field: Int, s: String):
    var bs = List[UInt8]()
    for b in s.as_bytes():
        bs.append(b)
    _pb_bytes(out, field, bs)


def _pb_value_info(name: String) -> List[UInt8]:
    var vi = List[UInt8]()
    _pb_str(vi, 1, name)
    return vi^


def _pb_f32_init(name: String, dims: List[Int], vals: List[Float32]) -> List[UInt8]:
    var t = List[UInt8]()
    for d in dims:
        _pb_varint(t, (1 << 3) | 0)
        _pb_varint(t, d)
    _pb_varint(t, (2 << 3) | 0)
    _pb_varint(t, DT_F32)
    _pb_str(t, 8, name)
    var raw = List[UInt8](length=len(vals) * 4, fill=0)
    var p = Pointer[Float32, MutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    for k in range(len(vals)):
        p.unsafe_offset(k).unsafe_store[alignment=1](vals[k])
    _pb_bytes(t, 9, raw)
    return t^


def _pb_i64_init(name: String, dims: List[Int], vals: List[Int64]) -> List[UInt8]:
    var t = List[UInt8]()
    for d in dims:
        _pb_varint(t, (1 << 3) | 0)
        _pb_varint(t, d)
    _pb_varint(t, (2 << 3) | 0)
    _pb_varint(t, DT_I64)
    _pb_str(t, 8, name)
    var raw = List[UInt8](length=len(vals) * 8, fill=0)
    var p = Pointer[Int64, MutAnyOrigin](unsafe_from_address=Int(raw.unsafe_ptr()))
    for k in range(len(vals)):
        p.unsafe_offset(k).unsafe_store[alignment=1](vals[k])
    _pb_bytes(t, 9, raw)
    return t^


def _pb_node(op: String, inputs: List[String], outputs: List[String], name: String) -> List[UInt8]:
    var nd = List[UInt8]()
    for inp in inputs:
        _pb_str(nd, 1, inp)
    for o in outputs:
        _pb_str(nd, 2, o)
    _pb_str(nd, 3, name)
    _pb_str(nd, 4, op)
    return nd^


def _pb_attr_ints(name: String, vals: List[Int]) -> List[UInt8]:
    var a = List[UInt8]()
    _pb_str(a, 1, name)
    # type = INTS (7)
    _pb_varint(a, (20 << 3) | 0)
    _pb_varint(a, 7)
    for v in vals:
        _pb_varint(a, (8 << 3) | 0)
        _pb_varint(a, v)
    return a^


def _pb_attr_int(name: String, val: Int) -> List[UInt8]:
    var a = List[UInt8]()
    _pb_str(a, 1, name)
    # type = INT (2)
    _pb_varint(a, (20 << 3) | 0)
    _pb_varint(a, 2)
    _pb_varint(a, (3 << 3) | 0)
    _pb_varint(a, val)
    return a^


def _build_synthetic_kimodo_denoiser(path: String) raises -> OnnxModel:
    """Builds a real minimal ONNX graph accepting all 7 Kimodo denoiser inputs and producing
    valid `[3, frames, 369]` `predicted_clean_motion` that depends on `motion`, `text_embedding`,
    `first_heading_angle`, and `observed_motion`."""
    var graph = List[UInt8]()

    # Graph inputs (all 7 Kimodo bindings)
    for nm in [
        String("motion"),
        String("motion_valid"),
        String("text_embedding"),
        String("timestep"),
        String("first_heading_angle"),
        String("constraint_mask"),
        String("observed_motion"),
    ]:
        _pb_bytes(graph, 11, _pb_value_info(nm))

    # Graph output
    _pb_bytes(graph, 12, _pb_value_info("predicted_clean_motion"))

    # Initializers
    _pb_bytes(graph, 5, _pb_f32_init("scale_m", [1], [Float32(0.01)]))
    _pb_bytes(graph, 5, _pb_f32_init("scale_o", [1], [Float32(0.10)]))
    _pb_bytes(graph, 5, _pb_f32_init("scale_t", [1], [Float32(0.25)]))
    _pb_bytes(graph, 5, _pb_i64_init("shape_311", [3], [Int64(3), Int64(1), Int64(1)]))

    # Base pose with unit ortho-6D rotation bases in channels 95..274 so Kimodo._decode succeeds cleanly
    var base = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    base[6] = Float32(0.95)  # pelvis height
    for j in range(30):
        var off = 95 + j * 6
        base[off + 0] = Float32(1.0)  # X axis = (1, 0, 0)
        base[off + 4] = Float32(1.0)  # Y axis = (0, 1, 0)
    _pb_bytes(graph, 5, _pb_f32_init("base_pose", [1, 1, KIMODO_FEATURES], base))

    # Nodes:
    # 1. m_sc = motion * 0.01
    _pb_bytes(graph, 1, _pb_node("Mul", ["motion", "scale_m"], ["m_sc"], "mul_m"))
    # 2. o_sc = observed_motion * 0.10
    _pb_bytes(graph, 1, _pb_node("Mul", ["observed_motion", "scale_o"], ["o_sc"], "mul_o"))
    # 3. mo = m_sc + o_sc
    _pb_bytes(graph, 1, _pb_node("Add", ["m_sc", "o_sc"], ["mo"], "add_mo"))
    # 4. t_mean = ReduceMean(text_embedding, axes=[1, 2], keepdims=1) -> [3, 1, 1]
    var n_rm = _pb_node("ReduceMean", ["text_embedding"], ["t_mean"], "rm_text")
    _pb_bytes(n_rm, 5, _pb_attr_ints("axes", [1, 2]))
    _pb_bytes(n_rm, 5, _pb_attr_int("keepdims", 1))
    _pb_bytes(graph, 1, n_rm)
    # 5. t_sc = t_mean * 0.25
    _pb_bytes(graph, 1, _pb_node("Mul", ["t_mean", "scale_t"], ["t_sc"], "mul_t"))
    # 6. h_311 = Reshape(first_heading_angle, shape_311) -> [3, 1, 1]
    _pb_bytes(graph, 1, _pb_node("Reshape", ["first_heading_angle", "shape_311"], ["h_311"], "rsh_h"))
    # 7. h_sc = h_311 * 0.01
    _pb_bytes(graph, 1, _pb_node("Mul", ["h_311", "scale_m"], ["h_sc"], "mul_h"))
    # 8. th = t_sc + h_sc
    _pb_bytes(graph, 1, _pb_node("Add", ["t_sc", "h_sc"], ["th"], "add_th"))
    # 9. moth = mo + th
    _pb_bytes(graph, 1, _pb_node("Add", ["mo", "th"], ["moth"], "add_moth"))
    # 10. predicted_clean_motion = moth + base_pose
    _pb_bytes(graph, 1, _pb_node("Add", ["moth", "base_pose"], ["predicted_clean_motion"], "add_base"))

    var model = List[UInt8]()
    _pb_bytes(model, 7, graph)
    assert_true(write_bytes(path, model))
    var m = OnnxModel.load(path, 1)
    _ = remove_file(path)
    return m^


def test_kimodo_hoisted_conditioning_determinism() raises:
    print("  [3/4] #054 Kimodo.sample_conditioned hoisted conditioning determinism...")
    var pid = Int(external_call["getpid", Int32]())
    var onnx_path = "/tmp/flint_v14d_kimodo_synth_" + String(pid) + ".onnx"
    var denoiser = _build_synthetic_kimodo_denoiser(onnx_path)
    var mean = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    var scale = List[Float32](length=KIMODO_FEATURES, fill=Float32(1.0))
    var rest = List[Float32](length=90, fill=Float32(0.0))
    for j in range(30):
        rest[j * 3 + 1] = Float32(j) * Float32(0.05)

    var kimodo = Kimodo(denoiser^, mean^, scale^, rest^)

    var cond_a = KimodoConditioner()
    cond_a.encode_prompt("walk forward briskly and wave")
    cond_a.set_heading(Float32(0.35))
    cond_a.add_root_waypoint(0, MbVec3(Float32(0.0), Float32(0.95), Float32(0.0)))
    cond_a.add_root_waypoint(5, MbVec3(Float32(0.25), Float32(0.95), Float32(1.20)))

    # Two independent multi-step DDIM samples with identical seed & conditioner must be bit-identical
    var clip1 = kimodo.sample_conditioned(cond_a, frames=6, steps=5, seed=42, text_guidance=2.0, spatial_guidance=2.0)
    var clip2 = kimodo.sample_conditioned(cond_a, frames=6, steps=5, seed=42, text_guidance=2.0, spatial_guidance=2.0)
    assert_equal(clip1.num_frames(), 6)
    assert_equal(clip2.num_frames(), 6)
    for f in range(6):
        for j in range(30):
            var d = clip1.frames[f][j].p - clip2.frames[f][j].p
            assert_true(d.length() < Float32(1.0e-7), "hoisted sample_conditioned must be deterministic")
            assert_true(
                abs((clip1.frames[f][j].q.inverse() * clip2.frames[f][j].q).w) > Float32(0.999999),
                "hoisted sample_conditioned rotations must be deterministic",
            )

    # Changing conditioning (spatial waypoint + heading) must measurably change output across hoisted steps
    var cond_b = KimodoConditioner()
    cond_b.encode_prompt("walk forward briskly and wave")
    cond_b.set_heading(Float32(1.10))
    cond_b.add_root_waypoint(5, MbVec3(Float32(1.50), Float32(0.95), Float32(3.50)))
    var clip3 = kimodo.sample_conditioned(cond_b, frames=6, steps=5, seed=42, text_guidance=2.0, spatial_guidance=2.0)
    var delta_root = (clip3.frames[5][0].p - clip1.frames[5][0].p).length()
    assert_true(
        delta_root > Float32(1.0e-3),
        "hoisted conditioning inputs must actively influence multi-step DDIM sampling",
    )


# ---------------------------------------------------------------------------
# 4. #047-#050 Anim Runtime Unification (MmController stance/KCC + AnimPlugin)
# ---------------------------------------------------------------------------


def _make_stance_mm_db() -> MmDatabase:
    var db = MmDatabase()
    var sk = mm_stick_biped_skeleton()
    var nb = len(sk.names)
    var nf = 16
    db.nbones = nb
    db.nframes = nf
    db.nfeatures = 27
    db.ncontacts = 2
    db.names = sk.names.copy()
    db.parents = sk.parents.copy()
    # Two clips: frames 0..7 = STANCE_GROUND, frames 8..15 = STANCE_MELEE
    db.range_starts = [0, 8]
    db.range_stops = [8, 16]
    db.pos = List[Vec3](length=nf * nb, fill=Vec3(0.0, 0.0, 0.0))
    db.rot = List[Quat](length=nf * nb, fill=Quat.identity())
    db.vel = List[Vec3](length=nf * nb, fill=Vec3(0.0, 0.0, 0.0))
    db.ang = List[Vec3](length=nf * nb, fill=Vec3(0.0, 0.0, 0.0))
    db.contacts = List[Bool](length=nf * 2, fill=False)
    db.features = List[Float32](length=nf * 27, fill=Float32(0.0))
    db.features_offset = List[Float32](length=27, fill=Float32(0.0))
    db.features_scale = List[Float32](length=27, fill=Float32(1.0))
    db.frame_stances = List[Int](length=nf, fill=STANCE_GROUND)
    for f in range(nf):
        var is_melee = f >= 8
        db.frame_stances[f] = STANCE_MELEE if is_melee else STANCE_GROUND
        var local_f = f - (8 if is_melee else 0)
        db.pos[f * nb + 0] = Vec3(0.0, 0.0, Float32(local_f) * Float32(0.04))
        # Slightly closer feature on GROUND (0.0) vs MELEE (0.2) so stance filter MUST decide
        db.features[f * 27 + 15] = Float32(0.2) if is_melee else Float32(0.0)
    db.build_bounds()
    return db^


def test_anim_runtime_unification() raises:
    print("  [4/4] #047-#050 MmController query_stance, clamp_to_kcc root offset & AnimPlugin order/for_each...")

    # (a) MmController preserves query_stance instead of hardcoding -1
    var db = _make_stance_mm_db()
    var cfg = MmControllerConfig()
    cfg.ignore_range_end = 1
    cfg.ignore_surrounding = 1
    cfg.search_time = Float32(0.0)
    var mc = MmController(db.copy(), cfg)
    mc.set_stance(STANCE_MELEE)
    assert_equal(mc.query_stance, STANCE_MELEE)
    mc.search_timer = Float32(0.0)
    mc.update(MmInput.idle(), Float32(1.0 / 60.0))
    assert_true(
        mc.frame_index >= 8 and mc.frame_index < 16,
        "MmController must honor query_stance=STANCE_MELEE instead of hardcoding -1",
    )

    # (b) MotionMatchingComponent.step_mm_controller preserves inertialized root offset under clamp_to_kcc
    var model = mm_stick_biped_model(db)
    var sk = SkeletonInstance(len(model.nodes))
    sk.reset_to_rest(model)
    var mm_comp = MotionMatchingComponent()
    mm_comp.clamp_to_kcc = True
    var b2n = List[Int](capacity=db.nbones)
    for i in range(db.nbones):
        b2n.append(i)
    var mc2 = MmController(db.copy(), cfg)
    mm_comp.attach_mm_controller(mc2^, b2n^, use_lmm=False)
    mm_comp.set_stance(STANCE_GROUND)
    assert_equal(mm_comp.lmm_controllers[0].query_stance, STANCE_GROUND)
    # Place KCC 0.10m ahead of initial animation root (within clamp_max_distance=0.15m) so
    # inertialized root `mc.out.pos[0]` lags behind `kcc.foot_position()` by a non-zero offset!
    var kcc = CharacterController(Vec3(0.0, 0.9, 0.10))
    kcc.velocity = Vec3(0.0, 0.0, 1.0)
    mm_comp.desired_vel_world = Vec3(0.0, 0.0, 1.0)
    var step_res = mm_comp.step_mm_controller(
        sk, model, Float32(1.0 / 60.0), kcc.foot_position(), Quat.identity(), Int(Pointer(to=kcc))
    )
    assert_true(step_res[0])
    var expected_off = mm_comp.lmm_controllers[0].sim_rotation.normalized().conjugate().rotate(
        mm_comp.lmm_controllers[0].out.pos[0] - mm_comp.lmm_controllers[0].sim_position
    )
    assert_true(
        expected_off.length() > Float32(0.02),
        "test setup must have a real inertialized lag between out.pos[0] and kcc.foot_position()",
    )
    assert_true(
        (sk.pose.t[0] - expected_off).length() < Float32(1.0e-4),
        "clamp_to_kcc must preserve inertialized root offset in skel.pose.t[0] instead of zeroing it",
    )

    # (c) AnimPlugin schedule ordering: flrig_v2_runtime runs BEFORE foot_plant, full_body_ik & specialized_ik
    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var idx_flrig = -1
    var idx_fp = -1
    var idx_fbik = -1
    var idx_spik = -1
    var idx_fac = -1
    ref upd = app.schedule.stages[STAGE_UPDATE].systems
    for si in range(len(upd)):
        if upd[si].name == "flint.anim.flrig_v2_runtime":
            idx_flrig = si
        elif upd[si].name == "flint.anim.foot_plant":
            idx_fp = si
        elif upd[si].name == "flint.anim.full_body_ik":
            idx_fbik = si
        elif upd[si].name == "flint.anim.specialized_ik":
            idx_spik = si
        elif upd[si].name == "flint.anim.facial":
            idx_fac = si
    assert_true(idx_flrig >= 0 and idx_fp >= 0 and idx_fbik >= 0 and idx_spik >= 0 and idx_fac >= 0)
    assert_true(
        idx_flrig < idx_fp and idx_flrig < idx_fbik and idx_flrig < idx_spik,
        "AnimPlugin must schedule flrig_v2_runtime strictly BEFORE foot_plant, full_body_ik & specialized_ik",
    )

    # (d) Migrated for_each1 _sys_facial_rig_update steps multiple FacialRigComponent + VoiceMorphStream entities
    var ents_fac = List[Entity]()
    for _ in range(3):
        var e = app.world.spawn()
        var fac = FacialRigComponent()
        fac.auto_blink = False
        fac.auto_saccades = False
        var vm = VoiceMorphStream()
        var arkit = List[Float32](length=52, fill=Float32(0.0))
        arkit[ARKIT_JAW_OPEN] = Float32(0.75)
        vm.push_a2f_arkit_frame(arkit, blend=Float32(1.0))
        _ = app.world.insert[FacialRigComponent](e, fac^)
        _ = app.world.insert[VoiceMorphStream](e, vm^)
        ents_fac.append(e)
    app.step_one_frame(Float32(1.0 / 60.0))
    var updated_fac = 0
    for k in range(len(ents_fac)):
        var e = ents_fac[k]
        var fp = app.world.get_ptr[FacialRigComponent](e)
        var vp = app.world.get_ptr[VoiceMorphStream](e)
        assert_true(Bool(fp) and Bool(vp))
        assert_equal(vp.value()[unsafe_offset=0].frames_consumed, 1)
        if fp.value()[unsafe_offset=0].weights[ARKIT_JAW_OPEN] > Float32(0.05):
            updated_fac += 1
    assert_equal(updated_fac, 3, "for_each1 _sys_facial_rig_update must step all 3 facial entities")
    app.shutdown()


# ---------------------------------------------------------------------------
# 5. #054 KimodoWorker Thread-Safe OnnxModel Serialization & Off-Thread Text
# ---------------------------------------------------------------------------


def test_v15d_kimodo_worker_race_safety_and_off_thread_text() raises:
    print("  [5/8] v15-D #054 KimodoWorker 8-slot thread-safe serialization & off-thread text encoding...")
    var pid = Int(external_call["getpid", Int32]())
    var onnx_path = "/tmp/flint_v15d_kimodo_worker_test_" + String(pid) + ".onnx"
    var denoiser = _build_synthetic_kimodo_denoiser(onnx_path)
    var mean = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    var scale = List[Float32](length=KIMODO_FEATURES, fill=Float32(1.0))
    var rest = List[Float32](length=90, fill=Float32(0.0))
    for j in range(30):
        rest[j * 3 + 1] = Float32(j) * Float32(0.05)
    var kim = Kimodo(denoiser^, mean^, scale^, rest^)
    var worker = KimodoWorker.from_kimodo(kim^, slots=8)
    var text_enc = KimodoTextEncoder()

    var pool = JobPool()
    _ = pool.start(4)
    var slots = List[Int]()
    for s in range(8):
        var cond = KimodoConditioner()
        if s % 2 == 0:
            # Exercise pending_prompt path via KimodoConditioner.set_pending_prompt
            cond.set_pending_prompt("sprint forward swiftly" if (s == 0 or s == 4) else "turn left cautiously")
            var slot = worker.submit_async(
                pool,
                entity_bits=UInt64(1000 + s),
                conditioner=cond,
                frames=6,
                steps=2,
                seed=UInt32(100 + (s % 4)),
                text_guidance=Float32(1.5),
                spatial_guidance=Float32(1.5),
            )
            assert_true(slot >= 0, "KimodoWorker.submit_async must allocate an async slot")
            slots.append(slot)
        else:
            # Exercise submit_prompt_ids_async off-thread token path
            var tids = List[Int]()
            tids.append(10 + s)
            tids.append(20 + s)
            var slot = worker.submit_prompt_ids_async(
                pool,
                entity_bits=UInt64(1000 + s),
                token_ids=tids,
                prompt="turn right smoothly",
                encoder=text_enc,
                frames=6,
                steps=2,
                seed=UInt32(200 + s),
                text_guidance=Float32(1.5),
                spatial_guidance=Float32(1.5),
            )
            assert_true(slot >= 0, "KimodoWorker.submit_prompt_ids_async must allocate an async slot")
            slots.append(slot)

    var clip0_z = Float32(0.0)
    var clip4_z = Float32(0.0)
    for idx in range(len(slots)):
        var sl = slots[idx]
        var res = worker.wait_slot(pool, sl)
        assert_true(Bool(res), "KimodoWorker.wait_slot must return a valid clip for all 8 concurrent slots")
        var clip = res.take()
        assert_equal(len(clip.poses), 6)
        assert_true(clip.from_neural_model)
        assert_true(
            isfinite(clip.poses[0][0].p.x)
            and isfinite(clip.poses[0][0].p.y)
            and isfinite(clip.poses[0][0].p.z)
        )
        assert_true(worker.last_slot_encoded_off_thread(sl), "Off-thread prompt encoding flag must be set")
        if idx == 0:
            clip0_z = clip.poses[0][0].p.z
        elif idx == 4:
            clip4_z = clip.poses[0][0].p.z

    assert_equal(worker.model_lock_acquisitions(), Int64(8), "All 8 jobs must acquire the Kimodo OnnxModel lock")
    assert_equal(
        worker.model_lock_peak_concurrent(),
        Int64(1),
        "KimodoWorker must strictly serialize OnnxModel execution across all 8 slots (peak concurrency == 1)",
    )
    assert_true(
        abs(clip0_z - clip4_z) < Float32(1.0e-5),
        "Identical off-thread prompt + seed across concurrent slots must be bit-deterministic",
    )
    pool.stop()


# ---------------------------------------------------------------------------
# 6. #052 autorig unirig Y-Up <-> Z-Up Roundtrip via unirig_rig.rig_native_model
# ---------------------------------------------------------------------------


def test_v15d_unirig_yup_zup_roundtrip() raises:
    print("  [6/8] v15-D #052 autorig unirig Y-up/Z-up roundtrip & extract_rig_pipe_from_native_model...")
    var biped = _make_biped_mesh()
    var src_mdl = NativeModel()
    src_mdl.meshes.append(biped.copy())
    var mesh_nd = NativeNode()
    mesh_nd.name = "biped_mesh"
    mesh_nd.mesh = 0
    src_mdl.nodes.append(mesh_nd^)

    # Bake Y-up NativeModel -> Z-up BakedScene (exactly what unirig_rig.rig_native_model does)
    var baked = bake_native_model(src_mdl)
    var nv = len(baked.v) // 3
    var max_z = Float32(-1.0e9)
    var min_z = Float32(1.0e9)
    var max_y = Float32(-1.0e9)
    var min_y = Float32(1.0e9)
    for i in range(nv):
        var by = baked.v[i * 3 + 1]
        var bz = baked.v[i * 3 + 2]
        if bz > max_z:
            max_z = bz
        if bz < min_z:
            min_z = bz
        if by > max_y:
            max_y = by
        if by < min_y:
            min_y = by
    assert_true(
        (max_z - min_z) > Float32(1.5) and (max_z - min_z) > (max_y - min_y) * Float32(2.0),
        "bake_native_model must convert Y-up height into Z-up axis",
    )

    # Synthetic Z-up UniRig skeleton matching baked Z-up coordinates
    var sk = UrSkeleton()
    sk.names.append("hips")
    sk.names.append("spine")
    sk.names.append("head")
    sk.names.append("foot_l")
    sk.parents.append(-1)
    sk.parents.append(0)
    sk.parents.append(1)
    sk.parents.append(0)
    sk.joints.append(UrVec3(Float32(0.0), Float32(0.0), Float32(0.90)))
    sk.joints.append(UrVec3(Float32(0.0), Float32(0.0), Float32(1.30)))
    sk.joints.append(UrVec3(Float32(0.0), Float32(0.0), Float32(1.65)))
    sk.joints.append(UrVec3(Float32(-0.15), Float32(0.0), Float32(0.05)))
    sk.tails.append(UrVec3(Float32(0.0), Float32(0.0), Float32(1.30)))
    sk.tails.append(UrVec3(Float32(0.0), Float32(0.0), Float32(1.65)))
    sk.tails.append(UrVec3(Float32(0.0), Float32(0.0), Float32(1.75)))
    sk.tails.append(UrVec3(Float32(-0.15), Float32(0.0), Float32(0.0)))

    var nj = sk.num_bones()
    var dense_w = List[Float32](length=nv * nj, fill=Float32(0.0))
    for vi in range(nv):
        var vz = baked.v[vi * 3 + 2]
        if vz < Float32(0.5):
            dense_w[vi * nj + 3] = Float32(1.0)
        elif vz < Float32(1.1):
            dense_w[vi * nj + 0] = Float32(1.0)
        elif vz < Float32(1.48):
            dense_w[vi * nj + 1] = Float32(1.0)
        else:
            dense_w[vi * nj + 2] = Float32(1.0)

    # skin_baked_model converts Z-up back to Y-up via _zup_to_yup, then rig_pipe extracts Y-up rig
    var skinned = skin_baked_model(baked, sk, dense_w, centers=True)
    var bones = List[RigBoneSegment]()
    var rig = FrigRigDef()
    var res = RigPipeResult()
    var ok = extract_rig_pipe_from_native_model(skinned, "unirig_yup_test", bones, rig, res)
    assert_true(ok, "extract_rig_pipe_from_native_model must succeed on skin_baked_model output")
    assert_equal(len(bones), 4)
    assert_equal(len(rig.joints), 4)
    assert_true(res.has_bound_mesh and res.cor_computed)
    # Head joint (index 2) was at Z-up (0, 0, 1.65) -> must be Y-up (0, 1.65, 0)
    assert_true(
        abs(bones[2].head.y - Float32(1.65)) < Float32(0.05) and abs(bones[2].head.z) < Float32(0.05),
        "Extracted UniRig head joint must be in Y-up coordinates (y ~ 1.65, z ~ 0)",
    )
    # Foot joint (index 3) was at Z-up (-0.15, 0, 0.05) -> must be Y-up (-0.15, 0.05, 0)
    assert_true(
        abs(bones[3].head.x - Float32(-0.15)) < Float32(0.05)
        and abs(bones[3].head.y - Float32(0.05)) < Float32(0.05),
        "Extracted UniRig foot joint must be in Y-up coordinates",
    )
    # Direct ur_skeleton_to_flrig default also converts Z-up -> Y-up
    var direct_rig = ur_skeleton_to_flrig(sk, "direct_ur")
    assert_equal(len(direct_rig.joints), 4)
    # Spine (parent hips) local translation in Y-up should be +0.40 on Y (not Z)
    assert_true(
        abs(direct_rig.joints[1].translation.y - Float32(0.40)) < Float32(0.02)
        and abs(direct_rig.joints[1].translation.z) < Float32(0.02),
        "ur_skeleton_to_flrig must default to Z-up -> Y-up conversion",
    )


# ---------------------------------------------------------------------------
# 7. #047 & #048 MmDatabaseBuilder Stances + SIMD8 Cost, Animator Layers Over
#    MmController, and BLEND_NODE_STATE_MACHINE 1D BlendSpace + No Select Leak
# ---------------------------------------------------------------------------


def _make_rot_clip(name: String, node_idx: Int, q: Quat, root_z_end: Float32 = Float32(0.0)) -> NativeAnimation:
    var c = NativeAnimation()
    c.name = name
    c.duration = Float32(1.0)
    var ch_r = NativeChannel()
    ch_r.node = node_idx
    ch_r.path = 1
    ch_r.times.append(Float32(0.0))
    ch_r.times.append(Float32(1.0))
    for _ in range(2):
        ch_r.values.append(q.x)
        ch_r.values.append(q.y)
        ch_r.values.append(q.z)
        ch_r.values.append(q.w)
    c.channels.append(ch_r^)
    if abs(root_z_end) > Float32(1.0e-5):
        var ch_t = NativeChannel()
        ch_t.node = 0
        ch_t.path = 0
        ch_t.times.append(Float32(0.0))
        ch_t.times.append(Float32(1.0))
        ch_t.values.append(Float32(0.0))
        ch_t.values.append(Float32(0.0))
        ch_t.values.append(Float32(0.0))
        ch_t.values.append(Float32(0.0))
        ch_t.values.append(Float32(0.0))
        ch_t.values.append(root_z_end)
        c.channels.append(ch_t^)
    return c^


def test_v15d_mm_stances_simd8_animator_layers_and_sub_sm() raises:
    print("  [7/8] v15-D #047/#048 MmDatabaseBuilder stances/SIMD8, Animator layers over MmController & sub-SM...")

    # (a) MmDatabaseBuilder.add_clip populates frame_stances & SIMD8 cost matches
    var rsk = mm_stick_biped_skeleton()
    var nj = rsk.count()
    var builder = MmDatabaseBuilder(rsk.copy())
    var clip_g = RetargetClip(rsk.copy(), Float32(60.0))
    var clip_m = RetargetClip(rsk.copy(), Float32(60.0))
    for f in range(40):
        var rg = List[Quat](length=nj, fill=Quat.identity())
        var rm = List[Quat](length=nj, fill=Quat.identity())
        # Identical kinematics across STANCE_GROUND and STANCE_MELEE so stance_mismatch_cost MUST decide
        var z_pos = Float32(f) * Float32(0.020)
        clip_g.root.append(Vec3(0.0, 0.9, z_pos))
        clip_g.rotations.append(rg^)
        clip_m.root.append(Vec3(0.0, 0.9, z_pos))
        clip_m.rotations.append(rm^)
    builder.add_clip(clip_g, mirror=False, stance=STANCE_GROUND)
    builder.add_clip(clip_m, mirror=False, stance=STANCE_MELEE)
    var db = builder.finish()
    assert_equal(len(db.frame_stances), db.nframes)
    assert_true(db.nframes >= 70)
    assert_equal(db.frame_stances[0], STANCE_GROUND)
    assert_equal(db.frame_stances[db.nframes - 1], STANCE_MELEE)

    # MotionDatabase.from_mm_database preserves per-frame stances
    var mdb = MotionDatabase.from_mm_database(db)
    assert_equal(mdb.frames[db.nframes - 1].feature.stance_tag, STANCE_MELEE)

    # MmController stance filter + SIMD8 feature cost evaluation
    var cfg = MmControllerConfig()
    cfg.ignore_range_end = 2
    cfg.ignore_surrounding = 2
    cfg.search_time = Float32(0.0)
    var mc = MmController(db.copy(), cfg)
    mc.set_stance(STANCE_MELEE)
    mc.search_timer = Float32(0.0)
    mc.update(MmInput.idle(), Float32(1.0 / 60.0))
    assert_equal(
        db.frame_stances[mc.frame_index],
        STANCE_MELEE,
        "MmController must select STANCE_MELEE frames populated by MmDatabaseBuilder.add_clip",
    )
    var simd_cost = mc.evaluate_feature_cost_simd8(mc.frame_index)
    assert_true(isfinite(simd_cost) and simd_cost >= Float32(0.0))

    # (b) Animator.apply_layers_to_skeleton blends upper-body layer over MmController locomotion in AnimPlugin
    var model = mm_stick_biped_model(db)
    var upper_bone = 4 if len(model.nodes) > 4 else len(model.nodes) - 1
    var upper_rot = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.2))
    model.animations.append(_make_rot_clip("upper_wave", upper_bone, upper_rot))

    var g_layer = AnimGraphDef()
    var st_base = StateDef()
    st_base.name = "Base"
    st_base.clip = 0
    g_layer.states.append(st_base^)
    var mdef = MaskDef()
    mdef.name = "upper_mask"
    mdef.bones.append(model.nodes[upper_bone].name)
    mdef.weights.append(Float32(1.0))
    mdef.children = False
    g_layer.masks.append(mdef^)
    var lyr = LayerDef()
    lyr.name = "UpperBody"
    lyr.clip = 0
    lyr.mask = 0
    lyr.fade = Float32(0.0)
    lyr.weight = Float32(1.0)
    g_layer.layers.append(lyr^)
    var l_clips = List[ClipInfo]()
    l_clips.append(ClipInfo("upper_wave", Float32(1.0), True, Float32(1.0)))

    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var cache_opt = app.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(cache_opt))
    var mid = UInt64(9001)
    var gid = UInt64(9002)
    cache_opt.value()[unsafe_offset=0].register_model(mid, model.copy())
    cache_opt.value()[unsafe_offset=0].register_graph(gid, g_layer.copy(), l_clips.copy())

    var ent = app.world.spawn()
    var skc = SkeletonComponent(mid)
    skc.skeleton = SkeletonInstance(len(model.nodes))
    skc.skeleton.reset_to_rest(model)
    var mmc = MotionMatchingComponent()
    var b2n = List[Int](capacity=db.nbones)
    for i in range(db.nbones):
        b2n.append(i)
    mmc.attach_mm_controller(MmController(db.copy(), cfg), b2n^, use_lmm=False)
    var ac = AnimatorComponent(gid)
    ac.animator.configure(g_layer, l_clips)
    _ = app.world.insert[LocalTransform](ent, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    _ = app.world.insert[SkeletonComponent](ent, skc^)
    _ = app.world.insert[MotionMatchingComponent](ent, mmc^)
    _ = app.world.insert[AnimatorComponent](ent, ac^)

    app.step_one_frame(Float32(1.0 / 60.0))
    var sk_after = app.world.get_ptr[SkeletonComponent](ent)
    assert_true(Bool(sk_after))
    var actual_upper = sk_after.value()[unsafe_offset=0].skeleton.pose.r[upper_bone]
    assert_true(
        abs(actual_upper.dot(upper_rot)) > Float32(0.98),
        "Upper-body Animator.layers must blend cleanly on top of MmController locomotion pose",
    )
    app.shutdown()

    # (c) BLEND_NODE_STATE_MACHINE 1D blend-space phase + root-motion & Animator.select() no sub-SM leak
    var sm_model = NativeModel()
    var root_nd = NativeNode()
    root_nd.name = "Root"
    root_nd.children.append(1)
    var spine_nd = NativeNode()
    spine_nd.name = "spine"
    spine_nd.translation = Vec3(0.0, 1.0, 0.0)
    sm_model.nodes.append(root_nd^)
    sm_model.nodes.append(spine_nd^)
    sm_model.animations.append(_make_rot_clip("idle_c", 1, Quat.identity(), Float32(0.0)))
    sm_model.animations.append(
        _make_rot_clip("walk_c", 1, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.3)), Float32(1.2))
    )
    sm_model.animations.append(
        _make_rot_clip("run_c", 1, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.6)), Float32(2.4))
    )

    var gsm = AnimGraphDef()
    gsm.params.append("sub_mode")
    gsm.params.append("speed")
    # 1D blend space over walk_c (1) and run_c (2) driven by param 1 ("speed")
    var bs1 = BlendSpaceDef()
    bs1.name = "loco_1d"
    bs1.param = 1
    bs1.samples.append(BlendSampleDef(1, Float32(0.0)))
    bs1.samples.append(BlendSampleDef(2, Float32(1.0)))
    gsm.blend_spaces.append(bs1^)

    var idx_bn_1d = gsm.add_blend_node(BlendNodeDef.blend1d_node(0, "bn_loco_1d"))
    var idx_bn_sm = gsm.add_blend_node(BlendNodeDef.state_machine_node(1, 2, "bn_loco_sm"))

    # State 0: Top-level sub-SM container (NO TransitionDef anywhere in graph -> uses Animator.select()!)
    var st0 = StateDef()
    st0.name = "LocoRoot"
    st0.clip = -1
    st0.blend_node = idx_bn_sm
    st0.root_motion = ROOT_EXTRACT
    st0.when.append(Condition(0, OP_GE, Float32(0.0)))

    # State 1: sub-SM child (selected when sub_mode < 0.5)
    var st1 = StateDef()
    st1.name = "SubIdle"
    st1.clip = 0
    st1.when.append(Condition(0, OP_LT, Float32(0.5)))

    # State 2: sub-SM child with 1D blend space + ROOT_EXTRACT (selected when sub_mode >= 0.5, MUST NOT leak)
    var st2 = StateDef()
    st2.name = "SubLoco1D"
    st2.clip = -1
    st2.blend_node = idx_bn_1d
    st2.root_motion = ROOT_EXTRACT
    st2.when.append(Condition(0, OP_GE, Float32(0.5)))

    # State 3: hierarchical child state (parent_state=0, always-true `when`, MUST NOT leak)
    var st3 = StateDef()
    st3.name = "ChildNoLeak"
    st3.clip = 0
    st3.parent_state = 0
    st3.when.append(Condition(0, OP_GE, Float32(0.0)))

    gsm.states.append(st0^)
    gsm.states.append(st1^)
    gsm.states.append(st2^)
    gsm.states.append(st3^)

    var sm_clips = List[ClipInfo]()
    sm_clips.append(ClipInfo("idle_c", Float32(1.0), True, Float32(1.0)))
    sm_clips.append(ClipInfo("walk_c", Float32(1.0), True, Float32(1.0)))
    sm_clips.append(ClipInfo("run_c", Float32(1.0), True, Float32(1.0)))

    var anim_sm = Animator()
    anim_sm.configure(gsm, sm_clips)
    anim_sm.set(0, Float32(1.0))  # select sub_states[1] -> state 2 (SubLoco1D)
    anim_sm.set(1, Float32(0.5))  # halfway between walk_c (1.2m) and run_c (2.4m) -> 1.8m/s
    var total_root_z = Float32(0.0)
    for _ in range(10):
        anim_sm.update(sm_model, 1, Float32(0.05))
        assert_equal(
            anim_sm.state,
            0,
            "Animator.select() must NEVER leak sub-SM or child states into top-level state selection",
        )
        total_root_z += anim_sm.root_delta.z
    assert_true(
        anim_sm.node_phases[idx_bn_1d] > Float32(0.1),
        "BLEND_NODE_STATE_MACHINE must advance 1D blend-space phase",
    )
    assert_true(
        total_root_z > Float32(0.5),
        "BLEND_NODE_STATE_MACHINE must propagate 1D blend-space root motion (got " + String(total_root_z) + ")",
    )


# ---------------------------------------------------------------------------
# 8. #046, #050 & #051 8-Bone Apparel + Morph Transfer, Manifest Auto-Bind,
#    PhysicalAnim/SecondaryMotion Rollback & Async Audio2FaceResource
# ---------------------------------------------------------------------------


def test_v15d_apparel_8bone_manifest_autobind_rollback_and_async_a2f() raises:
    print("  [8/8] v15-D #046/#050/#051 8-bone apparel+morphs, manifest auto-bind, rollback & async A2F...")

    # (a) 8-influence apparel transfer + barycentric morph-delta transfer
    var body = NativeMesh()
    body.positions = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
    ]
    body.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    body.indices = [0, 1, 2, 0, 2, 3]
    for _ in range(4):
        body.joints.append(UInt16(0))
        body.joints.append(UInt16(1))
        body.joints.append(UInt16(2))
        body.joints.append(UInt16(3))
        body.weights.append(Float32(0.25))
        body.weights.append(Float32(0.20))
        body.weights.append(Float32(0.15))
        body.weights.append(Float32(0.12))
        body.joints_extra.append(UInt16(4))
        body.joints_extra.append(UInt16(5))
        body.joints_extra.append(UInt16(6))
        body.joints_extra.append(UInt16(7))
        body.weights_extra.append(Float32(0.10))
        body.weights_extra.append(Float32(0.08))
        body.weights_extra.append(Float32(0.06))
        body.weights_extra.append(Float32(0.04))
    body.morph_count = 2
    body.morph_names.append("chest_breathe")
    body.morph_names.append("shoulder_flex")
    for mi in range(2):
        var dz = Float32(0.04) if mi == 0 else Float32(0.09)
        for _ in range(4):
            body.morph_positions.append(Float32(0.0))
            body.morph_positions.append(Float32(0.0))
            body.morph_positions.append(dz)
            body.morph_normals.append(Float32(0.0))
            body.morph_normals.append(Float32(0.0))
            body.morph_normals.append(Float32(0.1) * Float32(mi + 1))

    var apparel = NativeMesh()
    apparel.positions = [
        Float32(0.25), Float32(0.25), Float32(0.02),
        Float32(0.75), Float32(0.25), Float32(0.02),
        Float32(0.50), Float32(0.75), Float32(0.02),
    ]
    apparel.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    apparel.indices = [0, 1, 2]
    var tcfg = TransferConfig()
    tcfg.max_influences = 8
    tcfg.transfer_morphs = True
    tcfg.smooth_iters = 0
    var trep = transfer_skin_weights(apparel, body, tcfg)
    assert_equal(trep.max_influences_used, 8, "8-influence apparel transfer must preserve all 8 bone influences")
    assert_equal(trep.extra_influence_vertices, 3)
    assert_true(apparel.has_extra_influences())
    for v in range(3):
        var wsum = (
            apparel.weights[v * 4 + 0]
            + apparel.weights[v * 4 + 1]
            + apparel.weights[v * 4 + 2]
            + apparel.weights[v * 4 + 3]
            + apparel.weights_extra[v * 4 + 0]
            + apparel.weights_extra[v * 4 + 1]
            + apparel.weights_extra[v * 4 + 2]
            + apparel.weights_extra[v * 4 + 3]
        )
        assert_true(abs(wsum - Float32(1.0)) < Float32(1.0e-4), "8-influence weights must sum to 1.0")
    assert_equal(trep.morph_targets_transferred, 2)
    assert_equal(apparel.morph_count, 2)
    assert_true(abs(apparel.morph_positions[2] - Float32(0.04)) < Float32(1.0e-3))
    assert_true(abs(apparel.morph_positions[3 * 3 + 2] - Float32(0.09)) < Float32(1.0e-3))

    # (b) AnimPlugin auto-binds AssetManifest.rbf_drivers & correctives
    var cm = NativeModel()
    var n0 = NativeNode()
    n0.name = "hips"
    n0.mesh = 0
    n0.children.append(1)
    var n1 = NativeNode()
    n1.name = "elbow"
    n1.translation = Vec3(0.0, 0.4, 0.0)
    cm.nodes.append(n0^)
    cm.nodes.append(n1^)
    var cm_mesh = NativeMesh()
    cm_mesh.morph_count = 2
    cm_mesh.morph_names.append("elbow_corr")
    cm_mesh.morph_names.append("rbf_bulge")
    cm.meshes.append(cm_mesh^)
    cm.morph_names.append("elbow_corr")
    cm.morph_names.append("rbf_bulge")
    cm.morph_weights = [Float32(0.0), Float32(0.0)]

    var manifest = AssetManifest()
    manifest.valid = True
    manifest.correctives.append(ManifestCorrective("elbow_corr", "elbow", Float32(1.2), Float32(0.0)))
    var rbf = ManifestRbfDriver("elbow", use_twist=False, sigma=Float32(0.8))
    rbf.morphs.append("rbf_bulge")
    var c_rest = ManifestRbfCenter(Float32(0.0), Float32(0.0), Float32(0.0))
    c_rest.target_weights.append(Float32(0.0))
    var c_flex = ManifestRbfCenter(Float32(0.8), Float32(0.0), Float32(0.0))
    c_flex.target_weights.append(Float32(1.0))
    rbf.centers.append(c_rest^)
    rbf.centers.append(c_flex^)
    manifest.rbf_drivers.append(rbf^)

    var app_m = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_m)
    var mc_opt = app_m.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(mc_opt))
    var cm_id = UInt64(7777)
    mc_opt.value()[unsafe_offset=0].register_model_with_manifest(cm_id, cm.copy(), manifest^)
    var e_m = app_m.world.spawn()
    var sk_m = SkeletonComponent(cm_id)
    sk_m.skeleton = SkeletonInstance(2)
    sk_m.skeleton.reset_to_rest(cm)
    sk_m.skeleton.pose.r[1] = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.8))
    _ = app_m.world.insert[SkeletonComponent](e_m, sk_m^)
    # Frame 1 auto-attaches PostIkDeformationComponent from AssetManifest; Frame 2 evaluates it
    app_m.step_one_frame(Float32(1.0 / 60.0))
    app_m.step_one_frame(Float32(1.0 / 60.0))
    var pi_ptr = app_m.world.get_ptr[PostIkDeformationComponent](e_m)
    var sk_ptr = app_m.world.get_ptr[SkeletonComponent](e_m)
    assert_true(Bool(pi_ptr) and Bool(sk_ptr), "AnimPlugin must auto-attach PostIkDeformationComponent from manifest")
    assert_equal(pi_ptr.value()[unsafe_offset=0].bound_manifest_model_id, cm_id)
    assert_true(0 in sk_ptr.value()[unsafe_offset=0].skeleton.pose.morphs)
    var m0 = sk_ptr.value()[unsafe_offset=0].skeleton.pose.morphs[0].copy()
    assert_true(
        len(m0) >= 2 and m0[0] > Float32(0.2) and m0[1] > Float32(0.2),
        "Auto-bound AssetManifest correctives and rbf_drivers must drive pose morph weights",
    )
    app_m.shutdown()

    # (c) PhysicalAnimComponent & SecondaryMotionComponent lossless binary/JSON & World rollback roundtrip
    var reg = ComponentRegistry()
    register_anim_codecs(reg)
    assert_true(reg.find_by_name("PhysicalAnimComponent") >= 0)
    assert_true(reg.find_by_name("SecondaryMotionComponent") >= 0)

    var app_rb = EngineApp(AppConfig(worker_threads=0))
    register_anim_components(app_rb.world)
    var e_rb = app_rb.world.spawn()

    var pac = PhysicalAnimComponent()
    pac.enabled = True
    pac.pelvis_syncs_transform = True
    _ = pac.animator.rsm.ragdoll.add_limb(ArticulatedLimbDef(0, -1, Float32(10.0), Float32(0.14), Float32(0.35)))
    _ = pac.animator.rsm.ragdoll.add_limb(ArticulatedLimbDef(1, 0, Float32(4.0), Float32(0.10), Float32(0.30)))
    pac.animator.hit(1, Vec3(35.0, 5.0, -10.0), Vec3(0.0, 1.2, 0.0))
    assert_equal(pac.animator.state, PA_BLEND)
    var saved_hit = pac.animator.hit_level[1]
    assert_true(saved_hit > Float32(0.1))

    var offs = List[Vec3]()
    offs.append(Vec3(0.0, -0.25, 0.0))
    offs.append(Vec3(0.0, -0.25, 0.0))
    offs.append(Vec3(0.0, -0.25, 0.0))
    var chain = DirectSpringChain(offs)
    chain.add_sphere_collider(Vec3(0.1, -0.3, 0.0), Float32(0.12))
    chain.add_capsule_collider(Vec3(-0.1, -0.2, 0.0), Vec3(-0.1, -0.5, 0.0), Float32(0.09))
    chain.reset(Vec3(0.0, 1.5, 0.0), Quat.identity())
    for k in range(5):
        chain.step(Float32(1.0 / 60.0), Vec3(Float32(k) * Float32(0.06), 1.5, 0.0), Quat.identity())
    var saved_tail = chain.tails[2]
    var saved_prev = chain.previous[2]
    var smc = SecondaryMotionComponent(chain^)
    smc.enabled = True
    smc.steps_executed = 5

    # Direct BlobWriter/BlobReader roundtrip
    var bw_pa = BlobWriter()
    pac.write_bin(bw_pa)
    var br_pa = BlobReader(bw_pa.data.copy())
    var pac_bin = PhysicalAnimComponent.read_bin(br_pa, PhysicalAnimComponent.SCHEMA_VERSION)
    assert_equal(pac_bin.animator.state, PA_BLEND)
    assert_true(abs(pac_bin.animator.hit_level[1] - saved_hit) < Float32(1.0e-6))

    var bw_sm = BlobWriter()
    smc.write_bin(bw_sm)
    var br_sm = BlobReader(bw_sm.data.copy())
    var smc_bin = SecondaryMotionComponent.read_bin(br_sm, SecondaryMotionComponent.SCHEMA_VERSION)
    assert_equal(smc_bin.steps_executed, 5)
    assert_equal(len(smc_bin.chain.colliders), 1)
    assert_equal(len(smc_bin.chain.capsule_colliders), 1)
    assert_true((smc_bin.chain.tails[2] - saved_tail).length() < Float32(1.0e-6))

    # Full ECS World snapshot_blob -> mutate -> restore_blob lossless rollback
    _ = app_rb.world.insert[PhysicalAnimComponent](e_rb, pac^)
    _ = app_rb.world.insert[SecondaryMotionComponent](e_rb, smc^)
    var snap = app_rb.world.snapshot_blob()
    var hash_before = app_rb.world.state_checksum()

    # Mutate both components after snapshot
    var pa_mut = app_rb.world.get_ptr_mut[PhysicalAnimComponent](e_rb)
    var sm_mut = app_rb.world.get_ptr_mut[SecondaryMotionComponent](e_rb)
    assert_true(Bool(pa_mut) and Bool(sm_mut))
    pa_mut.value()[unsafe_offset=0].animator.hit_level[1] = Float32(0.0)
    pa_mut.value()[unsafe_offset=0].animator.hits = 99
    sm_mut.value()[unsafe_offset=0].chain.tails[2] = Vec3(9.0, 9.0, 9.0)
    sm_mut.value()[unsafe_offset=0].steps_executed = 999
    assert_true(app_rb.world.state_checksum() != hash_before)

    app_rb.world.restore_blob(snap)
    assert_equal(app_rb.world.state_checksum(), hash_before, "World rollback must restore exact state_checksum()")
    var pa_rest = app_rb.world.get_ptr[PhysicalAnimComponent](e_rb)
    var sm_rest = app_rb.world.get_ptr[SecondaryMotionComponent](e_rb)
    assert_true(Bool(pa_rest) and Bool(sm_rest))
    assert_equal(pa_rest.value()[unsafe_offset=0].animator.state, PA_BLEND)
    assert_true(abs(pa_rest.value()[unsafe_offset=0].animator.hit_level[1] - saved_hit) < Float32(1.0e-6))
    assert_equal(sm_rest.value()[unsafe_offset=0].steps_executed, 5)
    assert_true((sm_rest.value()[unsafe_offset=0].chain.tails[2] - saved_tail).length() < Float32(1.0e-6))
    assert_true((sm_rest.value()[unsafe_offset=0].chain.previous[2] - saved_prev).length() < Float32(1.0e-6))
    app_rb.shutdown()

    # (d) Non-blocking async Audio2FaceResource dispatch across multiple entities on JobPool
    var a2f_res = Audio2FaceResource()
    var a2f_pool = JobPool()
    _ = a2f_pool.start(2)
    var pcm_a = List[Float32](length=320, fill=Float32(0.15))
    var pcm_b = List[Float32](length=480, fill=Float32(-0.10))
    var ent_a = UInt64(101)
    var ent_b = UInt64(202)
    assert_true(a2f_res.submit_pcm_async(a2f_pool, ent_a, pcm_a, 16000, Float32(1.0)))
    assert_true(a2f_res.submit_pcm_async(a2f_pool, ent_b, pcm_b, 16000, Float32(0.8)))
    var ra = a2f_res.wait_entity_async(a2f_pool, ent_a)
    var rb = a2f_res.wait_entity_async(a2f_pool, ent_b)
    assert_true(ra[0] and rb[0] and (not ra[3]) and (not rb[3]))
    assert_equal(a2f_res.async_jobs_submitted, 2)
    assert_equal(a2f_res.async_jobs_completed, 2)
    assert_true(not a2f_res.is_entity_busy(ent_a) and not a2f_res.is_entity_busy(ent_b))
    assert_equal(a2f_res.entity_streams[ent_a].total_samples_pushed, 320)
    assert_equal(a2f_res.entity_streams[ent_b].total_samples_pushed, 480)
    a2f_pool.stop()


def _append_box_mesh(mut mesh: NativeMesh, lo: Vec3, hi: Vec3, segs_y: Int = 2):
    """Appends a subdivided closed box `[lo, hi]` with outward triangle winding."""
    var sy = max(1, segs_y)
    var base = mesh.vertex_count()
    # Rings along Y: 4 corners per ring
    for r in range(sy + 1):
        var y = lo.y + (hi.y - lo.y) * (Float32(r) / Float32(sy))
        var pts = [
            Vec3(lo.x, y, lo.z),
            Vec3(hi.x, y, lo.z),
            Vec3(hi.x, y, hi.z),
            Vec3(lo.x, y, hi.z),
        ]
        for k in range(4):
            mesh.positions.append(pts[k].x)
            mesh.positions.append(pts[k].y)
            mesh.positions.append(pts[k].z)
            mesh.normals.append(Float32(0.0))
            mesh.normals.append(Float32(1.0))
            mesh.normals.append(Float32(0.0))
    for r in range(sy):
        var r0 = base + r * 4
        var r1 = base + (r + 1) * 4
        for k in range(4):
            var kn = (k + 1) % 4
            var a = r0 + k; var b = r0 + kn; var c = r1 + kn; var d = r1 + k
            mesh.indices.append(a); mesh.indices.append(b); mesh.indices.append(c)
            mesh.indices.append(a); mesh.indices.append(c); mesh.indices.append(d)
    # Bottom and top caps
    mesh.indices.append(base + 0); mesh.indices.append(base + 2); mesh.indices.append(base + 1)
    mesh.indices.append(base + 0); mesh.indices.append(base + 3); mesh.indices.append(base + 2)
    var top = base + sy * 4
    mesh.indices.append(top + 0); mesh.indices.append(top + 1); mesh.indices.append(top + 2)
    mesh.indices.append(top + 0); mesh.indices.append(top + 2); mesh.indices.append(top + 3)


def _weld_close_verts(mut mesh: NativeMesh, eps: Float32 = Float32(0.03)):
    """Welds vertices within `eps` so attached limb boxes share real mesh-topology edges."""
    var vc = mesh.vertex_count()
    var eps2 = eps * eps
    var remap = List[Int](capacity=vc)
    for i in range(vc):
        remap.append(i)
    for i in range(vc):
        if remap[i] != i:
            continue
        var pi = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        for j in range(i + 1, vc):
            if remap[j] != j:
                continue
            var pj = Vec3(mesh.positions[j * 3], mesh.positions[j * 3 + 1], mesh.positions[j * 3 + 2])
            if (pj - pi).length_squared() <= eps2:
                remap[j] = i
    for k in range(len(mesh.indices)):
        mesh.indices[k] = remap[mesh.indices[k]]


def test_v16d_8inf_skinning_and_crossfade_ahead() raises:
    print("  [9/12] v16-D #046/#047 8-influence exact skinning+morph_tangents & find_transition+CrossfadeStack ahead...")

    # (a) #046: Unified 8-influence exact skinning + morph_tangents + skin_tangent_n (LBS / DQS / COR)
    var skin = NativeSkin()
    var mats = List[Mat4](capacity=8)
    for bi in range(8):
        skin.joints.append(bi)
        var ibm = Mat4()
        for c in range(16):
            skin.inverse_bind.append(ibm.values[c])
        var m = Mat4()
        if bi < 4:
            # First 4 bones stay near identity
            m.set(0, 3, Float32(0.0))
        else:
            # Bones 4..7 translate +1.0m along +X and rotate 30 deg around +Y
            var q = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.5235988))
            m = trs(Vec3(Float32(1.0), Float32(0.0), Float32(0.0)), q, Vec3(1.0, 1.0, 1.0))
        mats.append(m^)

    var mesh8 = NativeMesh()
    mesh8.positions = [Float32(0.0), Float32(1.0), Float32(0.0)]
    mesh8.normals = [Float32(0.0), Float32(0.0), Float32(1.0)]
    mesh8.tangents = [Float32(1.0), Float32(0.0), Float32(0.0), Float32(-1.0)]
    mesh8.centers = [Float32(0.0), Float32(0.8), Float32(0.0)]
    mesh8.joints = [UInt16(0), UInt16(1), UInt16(2), UInt16(3)]
    mesh8.weights = [Float32(0.15), Float32(0.15), Float32(0.10), Float32(0.10)]
    mesh8.joints_extra = [UInt16(4), UInt16(5), UInt16(6), UInt16(7)]
    mesh8.weights_extra = [Float32(0.15), Float32(0.15), Float32(0.10), Float32(0.10)]
    mesh8.morph_count = 1
    mesh8.morph_positions = [Float32(0.0), Float32(0.20), Float32(0.0)]
    mesh8.morph_normals = [Float32(0.0), Float32(0.0), Float32(0.0)]
    mesh8.morph_tangents = [Float32(0.0), Float32(0.60), Float32(0.0)]

    var mw_on: List[Float32] = [Float32(1.0)]
    var mw_off: List[Float32] = [Float32(0.0)]
    var methods = [SKIN_LBS, SKIN_DQS, SKIN_COR]
    for mi in range(len(methods)):
        var meth = methods[mi]
        var op = List[Float32](length=3, fill=Float32(0.0))
        var on = List[Float32](length=3, fill=Float32(0.0))
        var ot = List[Float32](length=4, fill=Float32(0.0))
        skin_mesh_to_buffers_exact(mesh8, skin, mats, None, meth, mw_on, op, on, ot)
        # Bones 4..7 hold 50% weight -> X must move significantly (~0.5m), proving extra4 influences are live!
        assert_true(op[0] > Float32(0.40), "8-influence exact skinning must include bones 4..7")
        assert_true(abs(op[1] - Float32(1.20)) < Float32(0.05), "morph_positions must apply before skinning")
        # morph_tangents shifts tangent along +Y, and Gram-Schmidt keeps it unit & orthogonal to normal
        assert_true(ot[1] > Float32(0.35), "morph_tangents must shift skinned tangent along +Y")
        assert_true(abs(ot[3] - Float32(-1.0)) < Float32(1.0e-5), "tangent handedness w must be preserved")
        var n_v = Vec3(on[0], on[1], on[2])
        var t_v = Vec3(ot[0], ot[1], ot[2])
        assert_true(abs(t_v.length() - Float32(1.0)) < Float32(1.0e-3), "skin_tangent_n output must be unit length")
        assert_true(abs(t_v.dot(n_v)) < Float32(1.0e-3), "skin_tangent_n must be Gram-Schmidt orthogonal to normal")

        # Verify zero-morph tangent differs from morphed tangent
        var op0 = List[Float32](length=3, fill=Float32(0.0))
        var on0 = List[Float32](length=3, fill=Float32(0.0))
        var ot0 = List[Float32](length=4, fill=Float32(0.0))
        skin_mesh_to_buffers_exact(mesh8, skin, mats, None, meth, mw_off, op0, on0, ot0)
        assert_true(abs(ot[1] - ot0[1]) > Float32(0.25), "morph_tangents weight=1 must change output tangent")

    # Verify per-vertex `skin_mesh_vertex_exact` & `skin_mesh_position_exact` match `skin_mesh_to_buffers_exact`
    var pal = List[Float32](length=8 * PALETTE_FLOATS, fill=Float32(0.0))
    var drw = SkinDraw()
    drw.palette = Int(pal.unsafe_ptr())
    drw.joint_count = 8
    _ = fill_palette(drw.palette, skin, mats, None)
    drw.method = SKIN_DQS
    var j8s = List[UInt16](length=8, fill=UInt16(0))
    var w8s = List[Float32](length=8, fill=Float32(0.0))
    var v_exact = skin_mesh_vertex_exact(mesh8, 0, 1, drw, mw_on, True, True, j8s, w8s)
    var p_exact = skin_mesh_position_exact(mesh8, 0, 1, drw, mw_on, True, True, j8s, w8s)
    assert_true((v_exact[0] - p_exact).length() < Float32(1.0e-5), "skin_mesh_position_exact must match vertex_exact")
    _ = len(pal) + len(j8s) + len(w8s)

    # (b) #047: AnimGraphDef.find_transition + multi-hop CrossfadeStack C0 continuity + ahead compositing
    var m_cf = NativeModel()
    var rn0 = NativeNode(); rn0.name = "Root"; rn0.children.append(1)
    var rn1 = NativeNode(); rn1.name = "Hips"; rn1.translation = Vec3(0.0, 1.0, 0.0)
    m_cf.nodes.append(rn0^); m_cf.nodes.append(rn1^)
    var clip_ys = [Float32(1.0), Float32(2.0), Float32(3.0), Float32(0.2)]
    for ci in range(4):
        var an = NativeAnimation()
        an.name = "c" + String(ci)
        an.duration = Float32(1.0)
        an.loop = True
        var ch = NativeChannel()
        ch.node = 1
        ch.path = 0  # translation
        ch.times = [Float32(0.0), Float32(1.0)]
        var yv = clip_ys[ci]
        ch.values = [Float32(0.0), yv, Float32(0.0), Float32(0.0), yv, Float32(0.0)]
        an.channels.append(ch^)
        m_cf.animations.append(an^)

    var g = AnimGraphDef()
    g.params.append("mode")
    g.params.append("layer_on")
    var s0 = StateDef(); s0.name = "A"; s0.clip = 0; s0.when.append(Condition(0, OP_LT, Float32(0.5)))
    var s1 = StateDef(); s1.name = "B"; s1.clip = 1; s1.when.append(Condition(0, OP_LT, Float32(1.5)))
    var s2 = StateDef(); s2.name = "C"; s2.clip = 2
    g.states.append(s0^); g.states.append(s1^); g.states.append(s2^)
    # Wildcard transition first, followed by exact crossfade transitions to verify specificity in find_transition
    g.transitions.append(TransitionDef(-1, -1, Float32(0.08)))
    g.transitions.append(TransitionDef(0, 1, Float32(0.10), duration=Float32(0.25), blend_mode=TRANS_BLEND_CROSSFADE))
    g.transitions.append(TransitionDef(1, 2, Float32(0.10), duration=Float32(0.25), blend_mode=TRANS_BLEND_CROSSFADE))
    var ly = LayerDef()
    ly.name = "upper_add"
    ly.clip = 3
    ly.additive = True
    ly.fade = Float32(0.05)
    ly.inertialize_on_toggle = True
    ly.when.append(Condition(1, OP_GT, Float32(0.5)))
    g.layers.append(ly^)

    assert_equal(g.find_transition(0, 1), 1, "find_transition must prefer exact (0->1) over wildcard (*->*)")
    assert_equal(g.find_transition(1, 2), 2, "find_transition must prefer exact (1->2) over wildcard (*->*)")
    assert_equal(g.find_transition(2, 0), 0, "find_transition must fall back to wildcard (*->*)")

    var clips = List[ClipInfo]()
    for ci in range(4):
        clips.append(ClipInfo("c" + String(ci), Float32(1.0), True, Float32(1.0)))
    var anim = Animator()
    anim.configure(g, clips)
    # Deliberately keep anim.crossfade.enabled = False so find_transition's TRANS_BLEND_CROSSFADE drives it!
    anim.set(0, Float32(0.0))
    anim.update(m_cf, 41, Float32(0.04))
    assert_equal(anim.state, 0)
    assert_true(abs(anim.pose.t[1].y - Float32(1.0)) < Float32(0.01))

    # Hop 1: A -> B (crossfade)
    anim.set(0, Float32(1.0))
    anim.update(m_cf, 41, Float32(0.05))
    assert_equal(anim.state, 1)
    assert_equal(anim.crossfade.active_count(), 1, "find_transition must engage CrossfadeStack for non-directed TRANS_BLEND_CROSSFADE")
    var y_hop1 = anim.pose.t[1].y
    assert_true(y_hop1 > Float32(1.02) and y_hop1 < Float32(1.30), "Hop 1 must start smoothly near A=1.0")

    # Rapid Hop 2: B -> C on next frame (multi-hop without popping!)
    anim.set(0, Float32(2.0))
    anim.update(m_cf, 41, Float32(0.05))
    assert_equal(anim.state, 2)
    assert_equal(anim.crossfade.active_count(), 2, "Multi-hop A->B->C must retain both outgoing slots")
    var y_hop2 = anim.pose.t[1].y
    assert_true(
        abs(y_hop2 - y_hop1) < Float32(0.55) and y_hop2 < Float32(2.0),
        "Rapid multi-hop A->B->C must crossfade smoothly without popping toward B or C",
    )

    # Trigger layer toggle (fires Inertializer + ahead evaluation) WHILE CrossfadeStack is active!
    var nw_now = anim.crossfade.normalized_weights()
    var nw_ah = anim.crossfade.normalized_weights_ahead(Float32(0.05))
    assert_true(nw_ah[0] > nw_now[0], "normalized_weights_ahead must advance incoming weight monotonically")
    anim.set(1, Float32(1.0))
    anim.update(m_cf, 41, Float32(0.04))
    assert_true(anim.crossfade.active_count() >= 1)
    # `anim.ahead` must reflect the CrossfadeStack-composited trajectory (< 2.7), NOT raw state C (3.0)!
    assert_true(
        anim.ahead.t[1].y < Float32(2.75),
        "CrossfadeStack ahead compositing must blend active slots into Animator.ahead",
    )


def test_v16d_two_hand_grip_ik_and_unified_limits() raises:
    print("  [10/12] v16-D #049 TwoHandGripComponent->FullBodyIkComponent.solver & unified JointLimit/clamp_swing_twist_cone...")

    # (a) Unified JointLimit.to_joint_cone_limit() + limit_rotation() -> clamp_swing_twist_cone()
    var rest_q = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.35)).normalized()
    var cone_lim = JointLimit(
        joint=1,
        child=2,
        hinge=False,
        axis=Vec3(0.0, 1.0, 0.0),
        hinge_axis=Vec3(0.0, 0.0, 0.0),
        swing_min=Float32(0.0),
        swing_max=Float32(0.50),
        twist_max=Float32(0.40),
        off_axis=Float32(0.0),
    )
    var cone_jcl = cone_lim.to_joint_cone_limit(rest_q)
    assert_true(not cone_jcl.is_hinge)
    assert_true(abs(cone_jcl.swing_x_rad - Float32(0.50)) < Float32(1.0e-5))
    assert_true(abs(cone_jcl.twist_max_rad - Float32(0.40)) < Float32(1.0e-5))
    # Over-rotated swing + twist relative to rest_q
    var q_over = (Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.2)) * Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(1.1)) * rest_q).normalized()
    var r_cone = limit_rotation(cone_lim, q_over, rest_q)
    assert_true(r_cone[1] > Float32(0.5), "Over-limit cone rotation must report significant correction angle")
    var clamped_direct = clamp_swing_twist_cone(q_over, cone_jcl)
    assert_true(abs(r_cone[0].dot(clamped_direct)) > Float32(0.9999), "limit_rotation must match clamp_swing_twist_cone")

    # Anatomical hinge with optional off_axis tolerance (0.15 rad)
    var h_lim = JointLimit(
        joint=2,
        child=3,
        hinge=True,
        axis=Vec3(0.0, -1.0, 0.0),
        hinge_axis=Vec3(1.0, 0.0, 0.0),
        swing_min=Float32(-0.05),
        swing_max=Float32(1.40),
        twist_max=Float32(0.25),
        off_axis=Float32(0.15),
    )
    var h_jcl = h_lim.to_joint_cone_limit(rest_q)
    assert_true(h_jcl.is_hinge and h_jcl.hinge_allow_twist)
    assert_true(abs(h_jcl.hinge_off_axis_rad - Float32(0.15)) < Float32(1.0e-5))
    # Small in-tolerance off-axis swing (0.08 rad < 0.15 rad) + valid flexion (0.6 rad) must be preserved!
    var q_in_tol = (
        Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.08))
        * Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.60))
        * rest_q
    ).normalized()
    var r_in = limit_rotation(h_lim, q_in_tol, rest_q)
    assert_true(r_in[1] < Float32(0.02), "In-tolerance hinge off_axis swing must not be crushed to zero")
    # Excessive off-axis swing (0.75 rad > 0.15 rad) must be clamped back to <= 0.15 rad!
    var q_bad_off = (
        Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.75))
        * Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.60))
        * rest_q
    ).normalized()
    var r_off = limit_rotation(h_lim, q_bad_off, rest_q)
    assert_true(r_off[1] > Float32(0.4), "Excessive hinge off_axis swing must be clamped")
    var d_off = r_off[0].multiply(rest_q.conjugate()).normalized()
    var v_off = d_off.rotate(h_lim.axis)
    assert_true(abs(v_off.dot(h_lim.hinge_axis)) <= Float32(0.17), "Clamped hinge off_axis must stay within off_axis tolerance")

    # (b) Live TwoHandGripComponent wired through FullBodyIkComponent.solver in AnimPlugin
    var mdl = NativeModel()
    var n0 = NativeNode(); n0.name = "pelvis"; n0.children.append(1)
    var n1 = NativeNode(); n1.name = "torso"; n1.translation = Vec3(0.0, 0.4, 0.0); n1.children.append(2); n1.children.append(5)
    var n2 = NativeNode(); n2.name = "r_shoulder"; n2.translation = Vec3(0.20, 0.2, 0.0); n2.children.append(3)
    var n3 = NativeNode(); n3.name = "r_elbow"; n3.translation = Vec3(0.0, -0.3, 0.0); n3.children.append(4)
    var n4 = NativeNode(); n4.name = "r_hand"; n4.translation = Vec3(0.0, 0.0, 0.3)
    var n5 = NativeNode(); n5.name = "l_shoulder"; n5.translation = Vec3(-0.20, 0.2, 0.0); n5.children.append(6)
    var n6 = NativeNode(); n6.name = "l_elbow"; n6.translation = Vec3(0.0, -0.3, 0.0); n6.children.append(7)
    var n7 = NativeNode(); n7.name = "l_hand"; n7.translation = Vec3(0.0, -0.3, 0.0)
    mdl.nodes.append(n0^); mdl.nodes.append(n1^); mdl.nodes.append(n2^); mdl.nodes.append(n3^)
    mdl.nodes.append(n4^); mdl.nodes.append(n5^); mdl.nodes.append(n6^); mdl.nodes.append(n7^)

    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var cache_opt = app.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(cache_opt))
    var mid = UInt64(9049)
    cache_opt.value()[unsafe_offset=0].register_model(mid, mdl.copy())

    var e = app.world.spawn()
    var skc = SkeletonComponent(mid)
    skc.skeleton = SkeletonInstance(8)
    skc.skeleton.reset_to_rest(mdl)
    var l_hand_before = skc.skeleton.global_position(7)
    var r_hand_pos = skc.skeleton.global_position(4)
    var foregrip_off = Vec3(Float32(-0.15), Float32(0.05), Float32(0.18))
    var target_pos = r_hand_pos + foregrip_off

    var fbik = FullBodyIkComponent(pelvis_node=0, max_iters=24, enabled=True)
    # Strict 20-deg cone limit on l_elbow(6) so we can prove TwoHandGripComponent uses fbik.solver!
    fbik.solver.add_joint_limit(JointConeLimit.make(6, swing_deg=Float32(20.0), twist_min_deg=Float32(-10.0), twist_max_deg=Float32(10.0)))
    var grip = TwoHandGripComponent(
        dominant_hand_node=4,
        off_shoulder_node=5,
        off_elbow_node=6,
        off_hand_node=7,
        foregrip_local_offset=foregrip_off,
        weight=Float32(1.0),
        enabled=True,
        dominant_chain_root=2,
    )
    _ = app.world.insert[SkeletonComponent](e, skc^)
    _ = app.world.insert[FullBodyIkComponent](e, fbik^)
    _ = app.world.insert[TwoHandGripComponent](e, grip^)
    app.step_one_frame(Float32(1.0 / 60.0))

    var sk_after = app.world.get_ptr[SkeletonComponent](e)
    assert_true(Bool(sk_after))
    var l_hand_after = sk_after.value()[unsafe_offset=0].skeleton.global_position(7)
    var dist_before = (l_hand_before - target_pos).length()
    var dist_after = (l_hand_after - target_pos).length()
    assert_true(dist_after < dist_before, "TwoHandGripComponent must pull off-hand closer to weapon foregrip")
    # Verify l_elbow(6) obeyed the 20 deg (~0.35 rad) cone limit on FullBodyIkComponent.solver!
    var elbow_q = sk_after.value()[unsafe_offset=0].skeleton.pose.r[6].normalized()
    var elbow_ang = Float32(2.0) * (Float32(1.0) - abs(elbow_q.w))
    assert_true(
        elbow_ang < Float32(0.25),
        "TwoHandGripComponent must solve through live FullBodyIkComponent.solver respecting its joint limits",
    )
    app.shutdown()


def test_v16d_physical_anim_single_eval_and_modular_apparel() raises:
    print("  [11/12] v16-D #050 split PhysicalAnimator single target eval & #051 ModularApparelComponent ECS...")

    # (a) #050: Split push_world_targets (pre-physics) + readback_and_blend (post-physics) -> 1 eval/frame!
    var p_mdl = NativeModel()
    var pn0 = NativeNode(); pn0.name = "pelvis"; pn0.translation = Vec3(0.0, 1.0, 0.0); pn0.children.append(1)
    var pn1 = NativeNode(); pn1.name = "torso"; pn1.translation = Vec3(0.0, 0.4, 0.0)
    p_mdl.nodes.append(pn0^); p_mdl.nodes.append(pn1^)

    var app_pa = EngineApp(AppConfig(worker_threads=0))
    PhysicsPlugin().build(app_pa)
    AnimPlugin().build(app_pa)
    var c_pa = app_pa.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(c_pa))
    var p_mid = UInt64(9050)
    c_pa.value()[unsafe_offset=0].register_model(p_mid, p_mdl.copy())

    var e_pa = app_pa.world.spawn()
    var sk_pa = SkeletonComponent(p_mid)
    sk_pa.skeleton = SkeletonInstance(2)
    sk_pa.skeleton.reset_to_rest(p_mdl)
    var pac = PhysicalAnimComponent()
    pac.enabled = True
    pac.pelvis_syncs_transform = False
    _ = pac.animator.rsm.ragdoll.add_limb(ArticulatedLimbDef(0, -1, Float32(0.12), Float32(0.15), Float32(12.0)))
    _ = pac.animator.rsm.ragdoll.add_limb(ArticulatedLimbDef(1, 0, Float32(0.10), Float32(0.15), Float32(10.0)))
    pac.animator.set_base_weight(1, Float32(0.4))
    pac.animator.hit(1, Vec3(Float32(15.0), Float32(0.0), Float32(0.0)), Vec3(0.0, 1.4, 0.0))
    assert_equal(pac.animator.state, PA_BLEND)
    _ = app_pa.world.insert[LocalTransform](e_pa, LocalTransform(Vec3(0.0, 0.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    _ = app_pa.world.insert[SkeletonComponent](e_pa, sk_pa^)
    _ = app_pa.world.insert[PhysicalAnimComponent](e_pa, pac^)

    # Step 3 fixed-rate frames; each frame runs STAGE_FIXED_UPDATE (push_world_targets) -> PhysicsWorld.step -> STAGE_UPDATE (readback_and_blend)
    var step_dt = Float32(1.0 / 60.0)
    app_pa.step_one_frame(step_dt)
    var pa_p1 = app_pa.world.get_ptr[PhysicalAnimComponent](e_pa)
    assert_true(Bool(pa_p1))
    assert_equal(pa_p1.value()[unsafe_offset=0].animator.target_evals, 1, "PhysicalAnimator must evaluate targets strictly ONCE per frame (no double eval)")
    app_pa.step_one_frame(step_dt)
    app_pa.step_one_frame(step_dt)
    var pa_p3 = app_pa.world.get_ptr[PhysicalAnimComponent](e_pa)
    assert_true(Bool(pa_p3))
    assert_equal(pa_p3.value()[unsafe_offset=0].animator.target_evals, 3, "3 frames must produce exactly 3 target evaluations (never 6)")
    app_pa.shutdown()

    # (b) #051: ModularApparelComponent serialization + _sys_anim_modular_apparel + distance-attenuated morphs
    assert_true(abs(morph_distance_attenuation(Float32(0.0), Float32(0.15)) - Float32(1.0)) < Float32(1.0e-5))
    assert_true(abs(morph_distance_attenuation(Float32(0.075), Float32(0.15)) - Float32(0.5)) < Float32(1.0e-4))
    assert_true(abs(morph_distance_attenuation(Float32(0.20), Float32(0.15))) < Float32(1.0e-5))

    var reg = ComponentRegistry()
    register_anim_codecs(reg)
    assert_true(reg.find_by_name("ModularApparelComponent") >= 0, "ModularApparelComponent must be registered in register_anim_codecs")

    var comp_s = ModularApparelComponent(
        apparel_model_id=UInt64(8052),
        body_model_id=UInt64(8051),
        max_influences=8,
        morph_falloff_distance=Float32(0.15),
    )
    var bw = BlobWriter()
    comp_s.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var comp_b = ModularApparelComponent.read_bin(br, ModularApparelComponent.SCHEMA_VERSION)
    assert_equal(comp_b.apparel_model_id, UInt64(8052))
    assert_equal(comp_b.body_model_id, UInt64(8051))
    assert_equal(comp_b.max_influences, 8)
    assert_true(abs(comp_b.morph_falloff_distance - Float32(0.15)) < Float32(1.0e-5))
    var js = comp_s.write_json()
    var jbytes = List[UInt8](js.as_bytes())
    var jdoc = parse_json(jbytes)
    var comp_j = ModularApparelComponent.read_json(jdoc, jdoc.root)
    assert_equal(comp_j.apparel_model_id, UInt64(8052))
    assert_true(abs(comp_j.morph_falloff_distance - Float32(0.15)) < Float32(1.0e-5))

    # Build 8-influence body model with morph delta dz = 0.10 at z = 0
    var body_mdl = NativeModel()
    var bn = NativeNode(); bn.name = "body_root"; bn.mesh = 0
    body_mdl.nodes.append(bn^)
    var bskin = NativeSkin()
    for _ in range(8):
        bskin.joints.append(0)
        var ibm = Mat4()
        for c in range(16):
            bskin.inverse_bind.append(ibm.values[c])
    body_mdl.skins.append(bskin^)
    var bmesh = NativeMesh()
    bmesh.skin = 0
    bmesh.positions = [
        Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(1.0), Float32(0.0),
        Float32(0.0), Float32(1.0), Float32(0.0),
    ]
    bmesh.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    bmesh.indices = [0, 1, 2, 0, 2, 3]
    for _ in range(4):
        bmesh.joints.append(UInt16(0)); bmesh.joints.append(UInt16(1))
        bmesh.joints.append(UInt16(2)); bmesh.joints.append(UInt16(3))
        bmesh.weights.append(Float32(0.25)); bmesh.weights.append(Float32(0.20))
        bmesh.weights.append(Float32(0.15)); bmesh.weights.append(Float32(0.12))
        bmesh.joints_extra.append(UInt16(4)); bmesh.joints_extra.append(UInt16(5))
        bmesh.joints_extra.append(UInt16(6)); bmesh.joints_extra.append(UInt16(7))
        bmesh.weights_extra.append(Float32(0.10)); bmesh.weights_extra.append(Float32(0.08))
        bmesh.weights_extra.append(Float32(0.06)); bmesh.weights_extra.append(Float32(0.04))
    bmesh.morph_count = 1
    bmesh.morph_names.append("chest_expand")
    for _ in range(4):
        bmesh.morph_positions.append(Float32(0.0))
        bmesh.morph_positions.append(Float32(0.0))
        bmesh.morph_positions.append(Float32(0.10))
    body_mdl.meshes.append(bmesh^)
    body_mdl.morph_names.append("chest_expand")
    body_mdl.morph_weights = [Float32(0.0)]

    # Apparel mesh with 3 tight vertices (z = 0.01) and 3 loose/distant vertices (z = 0.12)
    var app_mdl = NativeModel()
    var an = NativeNode(); an.name = "jacket"; an.mesh = 0
    app_mdl.nodes.append(an^)
    var amesh = NativeMesh()
    amesh.positions = [
        Float32(0.25), Float32(0.25), Float32(0.01),
        Float32(0.75), Float32(0.25), Float32(0.01),
        Float32(0.50), Float32(0.75), Float32(0.01),
        Float32(0.25), Float32(0.25), Float32(0.12),
        Float32(0.75), Float32(0.25), Float32(0.12),
        Float32(0.50), Float32(0.75), Float32(0.12),
    ]
    amesh.indices = [0, 1, 2, 3, 4, 5]
    app_mdl.meshes.append(amesh^)

    var app_ap = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_ap)
    assert_true(app_ap.has_system(STAGE_UPDATE, "flint.anim.modular_apparel"), "AnimPlugin must schedule flint.anim.modular_apparel")
    var c_ap = app_ap.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(c_ap))
    var b_id = UInt64(8051)
    var a_id = UInt64(8052)
    c_ap.value()[unsafe_offset=0].register_model(b_id, body_mdl.copy())
    c_ap.value()[unsafe_offset=0].register_model(a_id, app_mdl.copy())

    var e_ap = app_ap.world.spawn()
    _ = app_ap.world.insert[SkeletonComponent](e_ap, SkeletonComponent(b_id))
    _ = app_ap.world.insert[ModularApparelComponent](
        e_ap,
        ModularApparelComponent(
            apparel_model_id=a_id,
            body_model_id=0,  # auto-resolve from SkeletonComponent!
            smooth_iters=0,
            max_influences=8,
            transfer_morphs=True,
            morph_falloff_distance=Float32(0.15),
        ),
    )
    app_ap.step_one_frame(Float32(1.0 / 60.0))
    var ap_p1 = app_ap.world.get_ptr[ModularApparelComponent](e_ap)
    assert_true(Bool(ap_p1))
    assert_equal(ap_p1.value()[unsafe_offset=0].transfers_completed, 1)
    assert_true(not ap_p1.value()[unsafe_offset=0].dirty)
    assert_equal(ap_p1.value()[unsafe_offset=0].last_vertices_transferred, 6)
    assert_equal(ap_p1.value()[unsafe_offset=0].last_max_influences_used, 8)
    assert_equal(ap_p1.value()[unsafe_offset=0].last_morph_targets_transferred, 1)

    var c_ro = app_ap.resources.get_ptr[AnimAssetCache]()
    assert_true(Bool(c_ro))
    var a_slot = c_ro.value()[unsafe_offset=0].find_model(a_id)
    assert_true(a_slot >= 0)
    ref tr_mesh = c_ro.value()[unsafe_offset=0].models[a_slot].meshes[0]
    assert_true(tr_mesh.has_extra_influences(), "ModularApparelComponent must transfer 8-bone weights")
    var tight_dz = tr_mesh.morph_positions[0 * 3 + 2]
    var loose_dz = tr_mesh.morph_positions[3 * 3 + 2]
    assert_true(tight_dz > Float32(0.09), "Tight apparel vertex (dist=0.01) must retain near-full morph delta")
    assert_true(
        loose_dz > Float32(0.005) and loose_dz < Float32(0.03),
        "Loose apparel vertex (dist=0.12) must receive smooth distance-attenuated morph delta",
    )

    # Frame 2: clean, no redundant re-transfer
    app_ap.step_one_frame(Float32(1.0 / 60.0))
    var ap_p2 = app_ap.world.get_ptr[ModularApparelComponent](e_ap)
    assert_equal(ap_p2.value()[unsafe_offset=0].transfers_completed, 1, "Clean apparel must not re-transfer redundantly")

    # Frame 3: re-registering updated apparel model bumps version and triggers automatic re-transfer!
    var c_mut2 = app_ap.resources.get_ptr_mut[AnimAssetCache]()
    c_mut2.value()[unsafe_offset=0].register_model(a_id, app_mdl.copy())
    app_ap.step_one_frame(Float32(1.0 / 60.0))
    var ap_p3 = app_ap.world.get_ptr[ModularApparelComponent](e_ap)
    assert_equal(ap_p3.value()[unsafe_offset=0].transfers_completed, 2, "Model update must automatically re-run weight transfer")
    app_ap.shutdown()


def test_v16d_reeb_graph_medial_skeleton_forking() raises:
    print("  [12/12] v16-D #052 Reeb-graph topology slab clustering & multi-limb fork detection...")

    # (a) Humanoid mesh (2 legs + torso + 2 T-pose arms + head) welded into connected topology
    var hum = NativeMesh()
    _append_box_mesh(hum, Vec3(-0.26, 0.0, -0.09), Vec3(-0.08, 0.85, 0.09), segs_y=4)  # L leg
    _append_box_mesh(hum, Vec3(0.08, 0.0, -0.09), Vec3(0.26, 0.85, 0.09), segs_y=4)   # R leg
    _append_box_mesh(hum, Vec3(-0.26, 0.84, -0.10), Vec3(0.26, 1.45, 0.10), segs_y=4) # Pelvis + torso
    _append_box_mesh(hum, Vec3(-0.85, 1.30, -0.07), Vec3(-0.25, 1.44, 0.07), segs_y=2) # L arm
    _append_box_mesh(hum, Vec3(0.25, 1.30, -0.07), Vec3(0.85, 1.44, 0.07), segs_y=2)   # R arm
    _append_box_mesh(hum, Vec3(-0.11, 1.44, -0.10), Vec3(0.11, 1.75, 0.10), segs_y=2)  # Head
    _weld_close_verts(hum, Float32(0.03))

    var h_bones = extract_medial_skeleton_from_mesh(hum, num_segments=8)
    assert_true(len(h_bones) >= 8, "Humanoid Reeb skeleton must emit branching multi-limb bones")
    assert_equal(h_bones[0].parent, -1, "Root bone must have parent == -1")
    var h_children = List[Int](length=len(h_bones), fill=0)
    var has_neg_x = False
    var has_pos_x = False
    for bi in range(len(h_bones)):
        if bi > 0:
            assert_true(
                h_bones[bi].parent >= 0 and h_bones[bi].parent < bi,
                "Reeb skeleton must form a valid topologically ordered tree (0 <= parent < idx)",
            )
            h_children[h_bones[bi].parent] += 1
        if h_bones[bi].tail.x < Float32(-0.40):
            has_neg_x = True
        if h_bones[bi].tail.x > Float32(0.40):
            has_pos_x = True
    var h_forks = 0
    var h_leaves = 0
    for bi in range(len(h_bones)):
        if h_children[bi] >= 2:
            h_forks += 1
        if h_children[bi] == 0:
            h_leaves += 1
    assert_true(h_forks >= 2, "Humanoid Reeb skeleton must detect >= 2 branching forks (pelvis + shoulders)")
    assert_true(h_leaves >= 4, "Humanoid Reeb skeleton must emit >= 4 limb/head leaves (not a single spine chain)")
    assert_true(has_neg_x and has_pos_x, "Humanoid Reeb skeleton must emit both left (-X) and right (+X) arm branches")

    # (b) Quadruped mesh (horizontal torso along Z + 4 hanging legs along -Y)
    var quad = NativeMesh()
    _append_box_mesh(quad, Vec3(-0.24, 0.55, -0.80), Vec3(0.24, 0.85, 0.80), segs_y=2)   # Torso (long Z)
    _append_box_mesh(quad, Vec3(-0.24, 0.0, -0.70), Vec3(-0.10, 0.56, -0.52), segs_y=3)  # Rear-L leg
    _append_box_mesh(quad, Vec3(0.10, 0.0, -0.70), Vec3(0.24, 0.56, -0.52), segs_y=3)    # Rear-R leg
    _append_box_mesh(quad, Vec3(-0.24, 0.0, 0.52), Vec3(-0.10, 0.56, 0.70), segs_y=3)    # Front-L leg
    _append_box_mesh(quad, Vec3(0.10, 0.0, 0.52), Vec3(0.24, 0.56, 0.70), segs_y=3)      # Front-R leg
    _weld_close_verts(quad, Float32(0.03))

    var q_bones = extract_medial_skeleton_from_mesh(quad, num_segments=6)
    assert_true(len(q_bones) >= 8, "Quadruped Reeb skeleton must emit spine + 4 branching legs")
    assert_equal(q_bones[0].parent, -1)
    var q_children = List[Int](length=len(q_bones), fill=0)
    var low_leg_tips = 0
    for bi in range(len(q_bones)):
        if bi > 0:
            assert_true(q_bones[bi].parent >= 0 and q_bones[bi].parent < bi)
            q_children[q_bones[bi].parent] += 1
        if q_bones[bi].tail.y < Float32(0.25):
            low_leg_tips += 1
    var q_forks = 0
    var q_leaves = 0
    for bi in range(len(q_bones)):
        if q_children[bi] >= 2:
            q_forks += 1
        if q_children[bi] == 0:
            q_leaves += 1
    assert_true(q_forks >= 2, "Quadruped Reeb skeleton must fork at front and rear hip/shoulder hubs")
    assert_true(q_leaves >= 4, "Quadruped Reeb skeleton must emit >= 4 limb leaves")
    assert_true(low_leg_tips >= 4, "Quadruped Reeb skeleton must reach down into all 4 legs")

    # (c) Simple single-column mesh must still emit a clean unbranched spine chain
    var col = NativeMesh()
    _append_box_mesh(col, Vec3(-0.15, 0.0, -0.15), Vec3(0.15, 1.8, 0.15), segs_y=6)
    var c_bones = extract_medial_skeleton_from_mesh(col, num_segments=5)
    assert_true(len(c_bones) >= 4)
    var c_children = List[Int](length=len(c_bones), fill=0)
    for bi in range(1, len(c_bones)):
        c_children[c_bones[bi].parent] += 1
    var c_forks = 0
    for bi in range(len(c_bones)):
        if c_children[bi] >= 2:
            c_forks += 1
    assert_equal(c_forks, 0, "Simple column mesh must emit a clean unbranched spine chain")


# ---------------------------------------------------------------------------
# 13. v17-D #049 & #046: W-Consistent Clamped-Joint Null-Space IK, RigComponent
#     .flrig Limits in _visit_grip (No FullBodyIkComponent) & Skeleton-Only Guard
# ---------------------------------------------------------------------------


def _make_chain_model_v17d() -> NativeModel:
    """4-node chain along +Y: 0(root) -> 1(j1) -> 2(j2) -> 3(tip)."""
    var mdl = NativeModel()
    var n0 = NativeNode()
    n0.name = "root"
    n0.children.append(1)
    mdl.nodes.append(n0^)
    var n1 = NativeNode()
    n1.name = "j1"
    n1.translation = Vec3(0.0, 0.5, 0.0)
    n1.base_translation = n1.translation
    n1.children.append(2)
    mdl.nodes.append(n1^)
    var n2 = NativeNode()
    n2.name = "j2"
    n2.translation = Vec3(0.0, 0.5, 0.0)
    n2.base_translation = n2.translation
    n2.children.append(3)
    mdl.nodes.append(n2^)
    var n3 = NativeNode()
    n3.name = "tip"
    n3.translation = Vec3(0.0, 0.5, 0.0)
    n3.base_translation = n3.translation
    mdl.nodes.append(n3^)
    mdl.roots.append(0)
    return mdl^


def test_v17d_w_consistent_nullspace_ik_rig_limits_and_skeleton_guard() raises:
    print("  [13/15] v17-D #049 & #046 W-consistent clamped-joint null-space IK, RigComponent grip limits & skeleton guard...")

    # (a) W-consistent null-space projection with non-uniform stiffness & clamped joint masking
    var mdl = _make_chain_model_v17d()
    var skel_a = SkeletonInstance()
    skel_a.ensure_topology(mdl)
    skel_a.update_matrices(mdl)
    var skel_b = skel_a.copy()

    # Non-uniform stiffness + tight cone limit on j1 (node 1: max swing = 8 deg)
    var solver_a = FullBodyIkSolver(pelvis_node=-1)
    solver_a.pelvis_pull_gain = Float32(0.0)
    solver_a.damping = Float32(0.08)
    solver_a.prepare(4)
    solver_a.set_bone_stiffness(0, Float32(0.75))
    solver_a.add_joint_limit(
        JointConeLimit.make(
            bone_node=1,
            twist_axis=Vec3(0.0, 1.0, 0.0),
            swing_deg=Float32(8.0),
            twist_min_deg=Float32(-5.0),
            twist_max_deg=Float32(5.0),
            stiffness=Float32(0.10),
        )
    )
    solver_a.set_bone_stiffness(2, Float32(0.05))
    var solver_b = solver_a.copy()

    # Tier 0: pull tip strongly sideways (+X) so j1 hits its 8-deg cone clamp
    var t0_target = Vec3(1.15, 0.70, 0.0)
    var effs_t0 = List[IkEffectorTarget]()
    effs_t0.append(IkEffectorTarget.position_rot(3, t0_target, pos_weight=Float32(1.0), priority=0))
    var res_t0 = solver_a.solve(skel_a, mdl, effs_t0, max_iters=24, tol=Float32(1.0e-3))

    # Tier 0 + Tier 1 (priority=1 look-at tilting +Z toward +Y/+Z) on same clamped chain
    var effs_both = List[IkEffectorTarget]()
    effs_both.append(IkEffectorTarget.position_rot(3, t0_target, pos_weight=Float32(1.0), priority=0))
    effs_both.append(
        IkEffectorTarget.look_at(
            3,
            Vec3(1.15, 2.5, 0.5),
            look_axis_local=Vec3(0.0, 0.0, 1.0),
            look_weight=Float32(0.85),
            priority=1,
        )
    )
    var res_both = solver_b.solve(skel_b, mdl, effs_both, max_iters=24, tol=Float32(1.0e-3))

    # Verify j1 was masked in `_ns_dof_comp` when clamped at its JointConeLimit bound
    var col_j1 = solver_b._ns_node_to_col[1]
    assert_true(col_j1 >= 0, "j1 must be an active joint in solver_b")
    assert_true(
        solver_b._ns_dof_comp[col_j1 * 3] == Float32(0.0)
        and solver_b._ns_dof_comp[col_j1 * 3 + 1] == Float32(0.0)
        and solver_b._ns_dof_comp[col_j1 * 3 + 2] == Float32(0.0),
        "#049: clamped j1 must have _ns_dof_comp masked to 0.0 during solve",
    )
    # Verify j1 strictly obeys its 8-degree cone limit
    var clamped_j1 = clamp_swing_twist_cone(skel_b.pose.r[1], solver_b.joint_limits[0])
    assert_true(
        abs(clamped_j1.dot(skel_b.pose.r[1])) > Float32(0.9999),
        "#049: j1 must remain strictly within JointConeLimit after W-consistent multi-tier solve",
    )
    # Verify Tier 1 did NOT degrade Tier 0 position convergence
    assert_true(
        res_both.max_pos_err_m <= res_t0.max_pos_err_m + Float32(0.03),
        "#049: W-consistent null-space Tier 1 must not degrade Tier 0 position residual",
    )

    # (b) RigComponent stores .flrig JointConeLimits & populates grip_solver so _visit_grip
    #     enforces anatomical rig limits even on entities WITHOUT FullBodyIkComponent (#049)
    var arm_mdl = NativeModel()
    var r0 = NativeNode(); r0.name = "chest"; r0.children.append(1); r0.children.append(4)
    arm_mdl.nodes.append(r0^)
    var r1 = NativeNode(); r1.name = "r_shoulder"; r1.translation = Vec3(0.2, 0.0, 0.0); r1.base_translation = r1.translation; r1.children.append(2)
    arm_mdl.nodes.append(r1^)
    var r2 = NativeNode(); r2.name = "r_elbow"; r2.translation = Vec3(0.3, 0.0, 0.0); r2.base_translation = r2.translation; r2.children.append(3)
    arm_mdl.nodes.append(r2^)
    var r3 = NativeNode(); r3.name = "r_hand"; r3.translation = Vec3(0.3, 0.0, 0.0); r3.base_translation = r3.translation
    arm_mdl.nodes.append(r3^)
    var l1 = NativeNode(); l1.name = "l_shoulder"; l1.translation = Vec3(-0.2, 0.0, 0.0); l1.base_translation = l1.translation; l1.children.append(5)
    arm_mdl.nodes.append(l1^)
    var l2 = NativeNode(); l2.name = "l_elbow"; l2.translation = Vec3(-0.3, 0.0, 0.0); l2.base_translation = l2.translation; l2.children.append(6)
    arm_mdl.nodes.append(l2^)
    var l3 = NativeNode(); l3.name = "l_hand"; l3.translation = Vec3(-0.3, 0.0, 0.0); l3.base_translation = l3.translation
    arm_mdl.nodes.append(l3^)
    arm_mdl.roots.append(0)

    # Author a .flrig with tight swing limit on l_elbow (max 10 deg = 0.1745 rad)
    var flrig = FrigRigDef("grip_limit_rig")
    var j_names: List[String] = ["chest", "r_shoulder", "r_elbow", "r_hand", "l_shoulder", "l_elbow", "l_hand"]
    var j_pars: List[Int] = [-1, 0, 1, 2, 0, 4, 5]
    for ji in range(len(j_names)):
        var jd = FrigJointDef(j_names[ji], j_pars[ji], arm_mdl.nodes[ji].translation, Quat.identity(), Vec3(1.0, 1.0, 1.0))
        if j_names[ji] == "l_elbow":
            jd.set_dof_limits(Float32(0.1745), Float32(0.1745), Float32(-0.08), Float32(0.08), Vec3(-1.0, 0.0, 0.0))
        flrig.joints.append(jd^)
    flrig.compute_inverse_bind_matrices()

    var app = EngineApp(AppConfig())
    var apl = AnimPlugin()
    apl.build(app)
    var cache_ptr = app.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(cache_ptr))
    var mid = UInt64(17049)
    var rid = UInt64(17050)
    cache_ptr.value()[unsafe_offset=0].register_model(mid, arm_mdl^)
    cache_ptr.value()[unsafe_offset=0].register_rig(rid, flrig^)

    var e_grip = app.world.spawn()
    var skc = SkeletonComponent(mid)
    _ = app.world.insert[SkeletonComponent](e_grip, skc^)
    var rcomp = RigComponent(bound=True, joint_count=7, rig_id=rid)
    _ = app.world.insert[RigComponent](e_grip, rcomp^)
    # Intentionally NO FullBodyIkComponent on e_grip!
    var grip = TwoHandGripComponent(
        dominant_hand_node=3,
        off_hand_node=6,
        foregrip_local_offset=Vec3(0.0, 0.45, 0.25),
        weight=Float32(1.0),
        enabled=True,
        dominant_chain_root=1,
        off_shoulder_node=4,
    )
    _ = app.world.insert[TwoHandGripComponent](e_grip, grip^)

    # (c) Also verify #046 skeleton-only AssetManifest auto-bind guard in _sys_anim_post_ik_deformation
    var helper_mdl = _make_chain_model_v17d()
    var h_nd = NativeNode()
    h_nd.name = "j1_half"
    h_nd.translation = Vec3(0.0, 0.5, 0.0)
    h_nd.base_translation = h_nd.translation
    helper_mdl.nodes[0].children.append(4)
    helper_mdl.nodes.append(h_nd^)

    var h_mf = AssetManifest()
    # Zero rbf_drivers, zero correctives — ONLY skeleton helper bone!
    var mb_h = ManifestBone("j1_half", "root", Vec3(0.0, 0.5, 0.0))
    mb_h.helper_kind = 1  # HELPER_HALF
    mb_h.helper_source = "j1"
    mb_h.helper_amount = Float32(0.5)
    h_mf.skeleton.append(mb_h^)
    var h_mid = UInt64(17046)
    cache_ptr.value()[unsafe_offset=0].register_model(h_mid, helper_mdl^)
    cache_ptr.value()[unsafe_offset=0].register_manifest(h_mid, h_mf^)

    var e_help = app.world.spawn()
    _ = app.world.insert[SkeletonComponent](e_help, SkeletonComponent(h_mid))

    app.step_one_frame(Float32(1.0 / 60.0))

    # Verify (b): RigComponent stored .flrig JointConeLimit & enforced it during _visit_grip
    var rc_after = app.world.get_ptr[RigComponent](e_grip)
    assert_true(Bool(rc_after))
    assert_true(rc_after.value()[unsafe_offset=0].v2_applied, "flrig v2 must apply onto RigComponent")
    assert_true(
        len(rc_after.value()[unsafe_offset=0].joint_limits) >= 1,
        "#049: RigComponent must persist .flrig JointConeLimits",
    )
    assert_equal(
        len(rc_after.value()[unsafe_offset=0].grip_solver.joint_limits),
        len(rc_after.value()[unsafe_offset=0].joint_limits),
        "#049: RigComponent.grip_solver must be populated from .flrig JointConeLimits",
    )
    var sk_after = app.world.get_ptr[SkeletonComponent](e_grip)
    assert_true(Bool(sk_after))
    var l_elbow_q = sk_after.value()[unsafe_offset=0].skeleton.pose.r[5]
    var l_elbow_clamped = clamp_swing_twist_cone(
        l_elbow_q, rc_after.value()[unsafe_offset=0].joint_limits[0]
    )
    assert_true(
        abs(l_elbow_q.dot(l_elbow_clamped)) > Float32(0.999),
        "#049: _visit_grip must enforce RigComponent .flrig cone limits without FullBodyIkComponent",
    )

    # Verify (c): skeleton-only AssetManifest auto-attached PostIkDeformationComponent (#046)
    assert_true(
        app.world.has[PostIkDeformationComponent](e_help),
        "#046: skeleton-only AssetManifest (len(mf.skeleton) > 0) must auto-bind PostIkDeformationComponent",
    )
    var dc_help = app.world.get_ptr[PostIkDeformationComponent](e_help)
    assert_true(
        Bool(dc_help) and dc_help.value()[unsafe_offset=0].stack.helpers.count() >= 1,
        "#046: auto-bound PostIkDeformationComponent must bind manifest.skeleton helper joints",
    )


# ---------------------------------------------------------------------------
# 14. v17-D #052: Reeb IK Chains Auto-Generation, Multi-Mesh World-Baked
#     load_glb & extract_rig_pipe_from_native_model, 8-Inf top_influences & CoR
# ---------------------------------------------------------------------------


def test_v17d_reeb_ik_chains_multimesh_8inf_cor_and_unirig() raises:
    print("  [14/15] v17-D #052 Reeb IK chains, multi-mesh world-baked load_glb/extract & 8-inf CoR/unirig...")

    # (a) Auto-generated FrigIkChainDef entries for 2+ bone reeb_limb_*/reeb_branch_* subtrees
    var hum = NativeMesh()
    _append_box_mesh(hum, Vec3(-0.22, 0.88, -0.11), Vec3(0.22, 1.50, 0.11), segs_y=3)
    _append_box_mesh(hum, Vec3(-0.12, 1.48, -0.10), Vec3(0.12, 1.76, 0.10), segs_y=2)
    _append_box_mesh(hum, Vec3(-0.22, 0.0, -0.09), Vec3(-0.06, 0.92, 0.09), segs_y=4)
    _append_box_mesh(hum, Vec3(0.06, 0.0, -0.09), Vec3(0.22, 0.92, 0.09), segs_y=4)
    _append_box_mesh(hum, Vec3(-0.68, 1.30, -0.07), Vec3(-0.20, 1.46, 0.07), segs_y=2)
    _append_box_mesh(hum, Vec3(0.20, 1.30, -0.07), Vec3(0.68, 1.46, 0.07), segs_y=2)
    _weld_close_verts(hum, Float32(0.03))

    var rp_med = eval_rig_pipe_with_mesh("autorig medial 20 | build_flrig reeb_hero", hum)
    assert_true(rp_med.ok and rp_med.has_flrig, "autorig medial + build_flrig must succeed")
    assert_true(
        len(rp_med.rig.ik_chains) >= 2,
        "#052: _compile_flrig_from_state must auto-generate >= 2 FrigIkChainDef entries for Reeb limbs",
    )
    for ci in range(len(rp_med.rig.ik_chains)):
        ref ch = rp_med.rig.ik_chains[ci]
        assert_equal(ch.chain_kind, FRIG_IK_TWO_BONE)
        assert_true(
            abs(ch.pole_local.length() - Float32(1.0)) < Float32(1.0e-3),
            "#052: auto-generated Reeb IK pole heuristic must be unit-length",
        )
        var found_r = False
        var found_m = False
        var found_e = False
        for ji in range(len(rp_med.rig.joints)):
            var jn = rp_med.rig.joints[ji].name
            if jn == ch.root_joint:
                found_r = True
            if jn == ch.mid_joint:
                found_m = True
            if jn == ch.end_joint:
                found_e = True
        assert_true(found_r and found_m and found_e, "#052: Reeb IK chain joints must exist in compiled rig")
    # Verify .flrig v2 round-trip preserves auto-generated Reeb IK chains
    var rt_rig = load_flrig_bytes(rp_med.flrig_bytes)
    assert_equal(len(rt_rig.ik_chains), len(rp_med.rig.ik_chains))

    # (b) Multi-mesh world-baked load_glb preserves ALL meshes (not just meshes[0])
    var lvl_a = BrushLevel()
    _ = lvl_a.add_box(Vec3(-0.2, 0.0, -0.2), Vec3(0.2, 0.6, 0.2))
    var m_a = lvl_a.build_mesh()
    var lvl_b = BrushLevel()
    _ = lvl_b.add_box(Vec3(-0.15, 0.0, -0.15), Vec3(0.15, 0.4, 0.15))
    var m_b = lvl_b.build_mesh()
    var multi_mdl = NativeModel()
    multi_mdl.meshes.append(m_a.copy())
    multi_mdl.meshes.append(m_b.copy())
    var nd0 = NativeNode(); nd0.name = "lower_part"; nd0.mesh = 0
    var nd1 = NativeNode(); nd1.name = "upper_part"; nd1.mesh = 1
    nd1.translation = Vec3(0.0, 1.5, 0.0)
    nd1.base_translation = nd1.translation
    multi_mdl.nodes.append(nd0^)
    multi_mdl.nodes.append(nd1^)
    multi_mdl.roots.append(0)
    multi_mdl.roots.append(1)

    var pid = Int(external_call["getpid", Int32]())
    var glb_path = "/tmp/flint_v17d_multimesh_" + String(pid) + ".glb"
    var glb_bytes = encode_native_glb(multi_mdl)
    assert_true(len(glb_bytes) >= 12 and write_bytes(glb_path, glb_bytes))
    var rp_glb = eval_rig_pipe("load_glb " + glb_path + " | autorig geodesic 16")
    _ = remove_file(glb_path)
    assert_true(rp_glb.ok and rp_glb.has_bound_mesh)
    var expected_total_v = m_a.vertex_count() + m_b.vertex_count()
    assert_equal(
        rp_glb.bound_vertices,
        expected_total_v,
        "#052: load_glb must merge ALL world-baked meshes (not only mdl.meshes[0])",
    )
    var max_y = Float32(-1.0e9)
    for vi in range(rp_glb.bound_mesh.vertex_count()):
        var py = rp_glb.bound_mesh.positions[vi * 3 + 1]
        if py > max_y:
            max_y = py
    assert_true(max_y > Float32(1.8), "#052: load_glb must bake node world transforms onto merged meshes")

    # (c) 8-influence unirig_rig.top_influences (6-arg) + multi-mesh skin_baked_model + extract_rig_pipe_from_native_model + compute_cor_n
    var dense_10 = List[Float32](length=2 * 10, fill=Float32(0.0))
    # Vertex 0: 10 weights (top 8 are joints 0..7; smallest 2 are joints 8, 9)
    var w10_vals: List[Float32] = [0.22, 0.18, 0.15, 0.13, 0.11, 0.09, 0.07, 0.04, 0.006, 0.004]
    for j in range(10):
        dense_10[j] = w10_vals[j]
    # Vertex 1: 6 weights
    for j in range(6):
        dense_10[10 + j] = Float32(6 - j)
    var tj4 = List[UInt16]()
    var tw4 = List[Float32]()
    var tj_ex = List[UInt16]()
    var tw_ex = List[Float32]()
    top_influences(dense_10, 10, tj4, tw4, tj_ex, tw_ex)
    assert_equal(len(tj4), 8)
    assert_equal(len(tj_ex), 8)
    var v0_sum = Float32(0.0)
    for s in range(4):
        v0_sum += tw4[s] + tw_ex[s]
        assert_true(Int(tj4[s]) < 8 and Int(tj_ex[s]) < 8, "top_influences 8-inf must drop smallest 2 weights")
    assert_true(abs(v0_sum - Float32(1.0)) < Float32(1.0e-5), "8-inf top_influences must renormalize to 1.0")
    assert_true(tw_ex[3] > Float32(0.0), "8th influence lane must be preserved")

    # End-to-end 2-mesh 8-bone UniRig bake -> skin_baked_model (8-inf + compute_cor_n) -> extract_rig_pipe_from_native_model
    var baked = bake_native_model(multi_mdl)
    var sk8 = UrSkeleton()
    for bi in range(8):
        sk8.joints.append(UrVec3(Float32(0.0), Float32(0.0), Float32(bi) * Float32(0.25)))
        sk8.tails.append(UrVec3(Float32(0.0), Float32(0.0), Float32(bi + 1) * Float32(0.25)))
        sk8.parents.append(bi - 1)
        sk8.names.append("ur_bone_" + String(bi))
    var total_v = len(baked.v) // 3
    var dense_8 = List[Float32](length=total_v * 8, fill=Float32(0.0))
    for vi in range(total_v):
        for bi in range(8):
            dense_8[vi * 8 + bi] = Float32(8 - ((vi + bi) % 8))
    var skinned8 = skin_baked_model(baked, sk8, dense_8, centers=True)
    assert_equal(skinned8.max_influences, 8, "#052: skin_baked_model must set max_influences=8 when >4 weights active")
    assert_equal(len(skinned8.meshes), 2)
    assert_true(skinned8.meshes[0].has_extra_influences() and skinned8.meshes[1].has_extra_influences())
    assert_equal(len(skinned8.meshes[0].centers), m_a.vertex_count() * 3)
    assert_equal(len(skinned8.meshes[1].centers), m_b.vertex_count() * 3)

    # Clear centers on mesh 1 to force extract_rig_pipe_from_native_model to recompute 8-inf compute_cor_n
    skinned8.meshes[1].centers.clear()
    var ex_bones = List[RigBoneSegment]()
    var ex_rig = FrigRigDef()
    var ex_res = RigPipeResult()
    var ok_ex = extract_rig_pipe_from_native_model(skinned8, "multi8", ex_bones, ex_rig, ex_res)
    assert_true(ok_ex and ex_res.has_bound_mesh and ex_res.cor_computed)
    assert_equal(
        ex_res.bound_vertices,
        expected_total_v,
        "#052: extract_rig_pipe_from_native_model must merge ALL world-baked meshes",
    )
    assert_true(
        ex_res.bound_mesh.has_extra_influences(),
        "#052: extract_rig_pipe_from_native_model must preserve 8-influence joints_extra/weights_extra",
    )
    assert_equal(len(ex_res.bound_mesh.centers), expected_total_v * 3)
    for ci in range(len(ex_res.bound_mesh.centers)):
        assert_true(isfinite(ex_res.bound_mesh.centers[ci]))


# ---------------------------------------------------------------------------
# 15. v17-D #054: Multi-Window 301..600-Frame Kimodo Chaining & Full Conditioning Params
# ---------------------------------------------------------------------------


def test_v17d_kimodo_multi_window_600f_and_conditioning_params() raises:
    print("  [15/15] v17-D #054 450f/600f multi-window Kimodo chaining & conditioning parameters...")

    # (a) Verify KimodoConditioner default conditioning parameters
    var c_def = KimodoConditioner()
    assert_equal(c_def.steps, 20)
    assert_true(abs(c_def.text_guidance - Float32(3.5)) < Float32(1.0e-5))
    assert_true(abs(c_def.spatial_guidance - Float32(2.0)) < Float32(1.0e-5))
    assert_equal(c_def.seed, 0)

    # (b) 450-frame multi-window ONNX KimodoWorker chaining via set_prefix_features
    var pid = Int(external_call["getpid", Int32]())
    var onnx_path = "/tmp/flint_v17d_kimodo_chain_" + String(pid) + ".onnx"
    var denoiser = _build_synthetic_kimodo_denoiser(onnx_path)
    var mean = List[Float32](length=KIMODO_FEATURES, fill=Float32(0.0))
    var scale = List[Float32](length=KIMODO_FEATURES, fill=Float32(1.0))
    var rest = List[Float32](length=90, fill=Float32(0.0))
    for j in range(30):
        rest[j * 3 + 1] = Float32(j) * Float32(0.05)
    var kim = Kimodo(denoiser^, mean^, scale^, rest^)
    var worker = KimodoWorker.from_kimodo(kim^, slots=2)

    var pool = JobPool()
    _ = pool.start(2)
    var cond450 = KimodoConditioner(steps=2, text_guidance=Float32(3.5), spatial_guidance=Float32(2.0), seed=17)
    cond450.encode_prompt("walk steadily across the courtyard and turn gently")
    cond450.add_root_waypoint(420, MbVec3(0.0, 0.95, 2.5), Float32(0.0), True)
    var seed_int: Int = 17
    var sl450 = worker.submit_async(
        pool,
        entity_bits=UInt64(5401),
        conditioner=cond450,
        frames=450,
        steps=2,
        seed=seed_int,
        text_guidance=Float32(3.5),
        spatial_guidance=Float32(2.0),
    )
    assert_true(sl450 >= 0, "#054: submit_async(frames=450) must allocate a slot")
    var res450 = worker.wait_slot(pool, sl450)
    assert_true(Bool(res450), "#054: 450-frame multi-window KimodoWorker job must complete")
    var clip450 = res450.take()
    assert_equal(len(clip450.poses), 450, "#054: 450-frame request must not truncate at 300")
    assert_true(clip450.from_neural_model, "#054: ONNX KimodoWorker multi-window output must use neural model")
    assert_equal(worker.last_slot_windows(sl450), 2, "#054: 450-frame clip must execute 2 chained windows")
    # Seam continuity across the 300-frame window boundary (frame 299 -> 300)
    var p299 = clip450.poses[299][0].p
    var p300 = clip450.poses[300][0].p
    var seam_jump = MbVec3(p300.x - p299.x, p300.y - p299.y, p300.z - p299.z).length()
    assert_true(
        isfinite(seam_jump) and seam_jump < Float32(0.25),
        "#054: 450-frame multi-window seam jump across 299->300 must be continuous (< 0.25m)",
    )
    for fi in range(450):
        assert_true(
            isfinite(clip450.poses[fi][0].p.x)
            and isfinite(clip450.poses[fi][0].p.y)
            and isfinite(clip450.poses[fi][0].p.z),
            "All 450 multi-window frames must have finite root positions",
        )

    # (c) 600-frame procedural fallback multi-window chaining via submit_prompt_async with Int seed & full params
    var fb_worker = KimodoWorker(slots=2)
    var tok = KimodoTokenizer()
    var enc = KimodoTextEncoder()
    var seed600: Int = 55
    var sl600 = fb_worker.submit_prompt_async(
        pool,
        entity_bits=UInt64(5402),
        prompt="jog smoothly down a long hallway",
        tokenizer=tok,
        encoder=enc,
        frames=600,
        steps=12,
        seed=seed600,
        text_guidance=Float32(4.0),
        spatial_guidance=Float32(1.5),
    )
    assert_true(sl600 >= 0)
    var res600 = fb_worker.wait_slot(pool, sl600)
    assert_true(Bool(res600))
    var clip600 = res600.take()
    assert_equal(len(clip600.poses), 600, "#054: 600-frame procedural request must emit all 600 frames")
    assert_true(fb_worker.last_slot_windows(sl600) >= 2, "#054: 600-frame clip must chain >= 2 windows")
    var q299 = clip600.poses[299][0].p
    var q300 = clip600.poses[300][0].p
    var jump_300 = MbVec3(q300.x - q299.x, q300.y - q299.y, q300.z - q299.z).length()
    var q584 = clip600.poses[584][0].p
    var q585 = clip600.poses[585][0].p
    var jump_585 = MbVec3(q585.x - q584.x, q585.y - q584.y, q585.z - q584.z).length()
    assert_true(
        jump_300 < Float32(0.15) and jump_585 < Float32(0.15),
        "#054: 600-frame chained procedural seams must be continuous (< 0.15m per frame)",
    )
    pool.stop()


# ---------------------------------------------------------------------------
# 16. v18-D #049: Hinge-Axis Projected 1-DOF Jacobian, Hinge Clamp Masking at
#     d_mag <= 1e-8, Unified FABRIK Delegation, FullBodyIkComponent Hinge Codec
#     & Full-Body / SDLS / FABRIK Chain Wiring in apply_flrig_v2_to_model_and_ik
# ---------------------------------------------------------------------------


def test_v18d_hinge_jacobian_clamp_mask_fabrik_and_fbik_codec() raises:
    print("  [16/17] v18-D #049 hinge-projected Jacobian, d_mag<=1e-8 hinge mask, unified FABRIK & FBIK codec...")

    # (a) Hinge-axis projected 1-DOF Jacobian: zero out-of-plane energy wasted on strict is_hinge=True joints
    var mdl = _make_chain_model_v17d()
    var sk_oop = SkeletonInstance()
    sk_oop.reset_to_rest(mdl)
    sk_oop.update_matrices(mdl)
    var s_oop = FullBodyIkSolver(pelvis_node=-1)
    s_oop.pelvis_pull_gain = Float32(0.0)
    s_oop.damping = Float32(0.05)
    s_oop.prepare(4)
    # Node 2 is a strict Z-axis hinge (moves strictly in XY plane); displace target purely along +Z
    s_oop.add_joint_limit(
        JointConeLimit.make_hinge(
            bone_node=2,
            hinge_axis=Vec3(0.0, 0.0, 1.0),
            hinge_min_deg=Float32(-120.0),
            hinge_max_deg=Float32(120.0),
            stiffness=Float32(0.05),
        )
    )
    var eff_oop = List[IkEffectorTarget]()
    eff_oop.append(
        IkEffectorTarget.position_rot(3, Vec3(0.0, 1.5, 0.45), pos_weight=Float32(1.0), chain_root_node=2, priority=0)
    )
    _ = s_oop.solve(sk_oop, mdl, eff_oop, max_iters=1, tol=Float32(1.0e-4))
    var col_h = s_oop._ns_node_to_col[2]
    assert_true(col_h >= 0)
    # Raw Jacobian step `_ns_dq` on strict Z-hinge for pure +Z target must have ZERO out-of-plane energy
    assert_true(
        abs(s_oop._ns_dq[col_h * 3 + 0]) < Float32(1.0e-6)
        and abs(s_oop._ns_dq[col_h * 3 + 1]) < Float32(1.0e-6)
        and abs(s_oop._ns_dq[col_h * 3 + 2]) < Float32(1.0e-6),
        "#049: strict hinge Jacobian must waste zero energy on pure out-of-plane target",
    )

    # Combined in-plane (+X) + out-of-plane (+Z) target on ball-joint j1(1) + strict Z-hinge j2(2)
    var sk_comb = SkeletonInstance()
    sk_comb.reset_to_rest(mdl)
    sk_comb.update_matrices(mdl)
    var s_comb = FullBodyIkSolver(pelvis_node=-1)
    s_comb.pelvis_pull_gain = Float32(0.0)
    s_comb.damping = Float32(0.08)
    s_comb.prepare(4)
    s_comb.add_joint_limit(
        JointConeLimit.make_hinge(
            bone_node=2,
            hinge_axis=Vec3(0.0, 0.0, 1.0),
            hinge_min_deg=Float32(-120.0),
            hinge_max_deg=Float32(120.0),
            stiffness=Float32(0.05),
        )
    )
    var eff_comb = List[IkEffectorTarget]()
    eff_comb.append(
        IkEffectorTarget.position_rot(3, Vec3(0.45, 1.15, 0.35), pos_weight=Float32(1.0), chain_root_node=1, priority=0)
    )
    var res_comb = s_comb.solve(sk_comb, mdl, eff_comb, max_iters=28, tol=Float32(1.0e-3))
    assert_true(res_comb.max_pos_err_m < Float32(0.02), "#049: ball + strict hinge chain must converge on 3D target")
    # Strict Z-hinge local rotation must be purely around Z (zero X/Y out-of-plane rotation)
    assert_true(
        abs(sk_comb.pose.r[2].x) < Float32(1.0e-5) and abs(sk_comb.pose.r[2].y) < Float32(1.0e-5),
        "#049: strict Z-hinge joint must keep zero X/Y out-of-plane rotation",
    )
    # Raw `_ns_dq` on strict hinge column must lie purely along world hinge axis `hw`
    var col_h2 = s_comb._ns_node_to_col[2]
    var hw2 = sk_comb.global_rotation(1).rotate(Vec3(0.0, 0.0, 1.0)).normalized()
    var dq_h2 = Vec3(s_comb._ns_dq[col_h2 * 3 + 0], s_comb._ns_dq[col_h2 * 3 + 1], s_comb._ns_dq[col_h2 * 3 + 2])
    var dq_perp = dq_h2 - hw2 * dq_h2.dot(hw2)
    assert_true(
        dq_perp.length() < Float32(1.0e-5),
        "#049: strict hinge Jacobian step _ns_dq must have zero component orthogonal to world hinge_axis",
    )

    # (b) Active-set hinge clamp masking in the `d_mag <= 1e-8` path
    var sk_hm = SkeletonInstance()
    sk_hm.reset_to_rest(mdl)
    var max_rad_8 = Float32(8.0) * _PI / Float32(180.0)
    # Pre-pose strict hinge j1(1) right at its +8 deg upper bound
    sk_hm.pose.r[1] = quat_from_scaled_angle_axis(Vec3(0.0, 0.0, max_rad_8))
    sk_hm.update_matrices(mdl)
    var exact_tip_pos = sk_hm.global_position(3)

    var s_hm = FullBodyIkSolver(pelvis_node=-1)
    s_hm.pelvis_pull_gain = Float32(0.0)
    s_hm.damping = Float32(0.08)
    s_hm.prepare(4)
    s_hm.add_joint_limit(
        JointConeLimit.make_hinge(
            bone_node=1,
            hinge_axis=Vec3(0.0, 0.0, 1.0),
            hinge_min_deg=Float32(-8.0),
            hinge_max_deg=Float32(8.0),
            stiffness=Float32(0.10),
        )
    )
    # Tier 0 target == exact current tip pos -> e_pos == 0 -> d_mag == 0 <= 1e-8 on Tier 0!
    # On iter 1, Tier 0 hits `d_mag <= 1e-8` and masks j1 to 0.0 BEFORE Tier 1 runs, keeping j1 frozen.
    var eff_hm = List[IkEffectorTarget]()
    eff_hm.append(IkEffectorTarget.position_rot(3, exact_tip_pos, pos_weight=Float32(1.0), priority=0))
    eff_hm.append(
        IkEffectorTarget.look_at(
            3,
            Vec3(-1.0, 1.2, 0.3),
            look_axis_local=Vec3(0.0, 0.0, 1.0),
            look_weight=Float32(0.9),
            priority=1,
        )
    )
    var q_j1_before = sk_hm.pose.r[1]
    var res_hm = s_hm.solve(sk_hm, mdl, eff_hm, max_iters=1, tol=Float32(1.0e-6))
    var col_hm = s_hm._ns_node_to_col[1]
    assert_true(col_hm >= 0)
    assert_true(
        s_hm._ns_dof_comp[col_hm * 3 + 0] == Float32(0.0)
        and s_hm._ns_dof_comp[col_hm * 3 + 1] == Float32(0.0)
        and s_hm._ns_dof_comp[col_hm * 3 + 2] == Float32(0.0),
        "#049: hinge joint sitting at bound must be masked in _ns_dof_comp even when d_mag <= 1e-8",
    )
    assert_true(
        abs(sk_hm.pose.r[1].dot(q_j1_before)) > Float32(0.99999),
        "#049: masked hinge joint must remain frozen during Tier 1 when masked at d_mag <= 1e-8",
    )
    assert_true(
        res_hm.max_pos_err_m < Float32(0.05),
        "#049: Tier 1 must stay in Tier 0 null-space when hinge is masked at d_mag <= 1e-8",
    )

    # Multi-iteration saturation: Tier 0 pulls tip strongly sideways so strict hinge j1 stays saturated at +8 deg
    var sk_hsat = SkeletonInstance()
    sk_hsat.reset_to_rest(mdl)
    sk_hsat.update_matrices(mdl)
    var s_hsat = s_hm.copy()
    s_hsat.set_bone_stiffness(0, Float32(0.75))
    s_hsat.set_bone_stiffness(2, Float32(0.05))
    var eff_hsat = List[IkEffectorTarget]()
    eff_hsat.append(IkEffectorTarget.position_rot(3, Vec3(-1.15, 0.70, 0.0), pos_weight=Float32(1.0), priority=0))
    eff_hsat.append(
        IkEffectorTarget.look_at(
            3,
            Vec3(-1.15, 2.2, 0.5),
            look_axis_local=Vec3(0.0, 0.0, 1.0),
            look_weight=Float32(0.85),
            priority=1,
        )
    )
    _ = s_hsat.solve(sk_hsat, mdl, eff_hsat, max_iters=24, tol=Float32(1.0e-3))
    var col_hsat = s_hsat._ns_node_to_col[1]
    assert_true(
        s_hsat._ns_dof_comp[col_hsat * 3 + 0] == Float32(0.0)
        and s_hsat._ns_dof_comp[col_hsat * 3 + 1] == Float32(0.0)
        and s_hsat._ns_dof_comp[col_hsat * 3 + 2] == Float32(0.0),
        "#049: saturated strict hinge joint must remain masked to 0.0 across multi-tier solve",
    )

    # (c) Unified `solve_ik_fabrik` delegates directly to `flint.core.ik.fabrik_constrained`
    var pts_a = List[Vec3]()
    for i in range(5):
        pts_a.append(Vec3(Float32(i) * Float32(0.35), Float32(0.0), Float32(0.0)))
    var pts_b = pts_a.copy()
    var tgt_f = Vec3(0.85, 0.65, 0.25)
    var fsol = solve_ik_fabrik(pts_a, tgt_f, max_cone_deg=Float32(70.0), max_iters=64, tol=Float32(1.0e-4))
    assert_true(fsol.converged and fsol.residual_m < Float32(1.0e-3))

    var cone_r = Float32(70.0) * _PI / Float32(180.0)
    var cones = List[Float32](length=4, fill=cone_r)
    cones[0] = _PI
    var rest_b = pts_b.copy()
    var rots_b = List[Quat](length=5, fill=Quat.identity())
    var lens_b = List[Float32](length=4, fill=Float32(0.0))
    var conv_b = fabrik_constrained(pts_b, rest_b, tgt_f, cones, rots_b, lens_b, iterations=64, tolerance=Float32(1.0e-4))
    assert_true(conv_b)
    for i in range(5):
        assert_true(
            (pts_a[i] - pts_b[i]).length() < Float32(1.0e-6),
            "#049: solve_ik_fabrik must match flint.core.ik.fabrik_constrained identically",
        )
    var jik_src = String(unsafe_from_utf8=read_bytes("src/flint/anim/jacobian_ik.mojo"))
    assert_true("fabrik_constrained(" in jik_src, "#049: jacobian_ik.mojo must delegate to fabrik_constrained")
    assert_true(not ("def _clamp_cone_dir" in jik_src), "#049: duplicate FABRIK _clamp_cone_dir must be removed")

    # (d) FullBodyIkComponent binary + JSON roundtrip of `hinge_off_axis_rad` & `hinge_allow_twist` (+ v2 compat)
    var fb_comp = FullBodyIkComponent(pelvis_node=0, max_iters=18, tol=Float32(2.0e-3), enabled=True)
    var hlim = JointConeLimit.make_hinge(
        bone_node=2,
        hinge_axis=Vec3(1.0, 0.0, 0.0),
        hinge_min_deg=Float32(0.0),
        hinge_max_deg=Float32(140.0),
        stiffness=Float32(0.12),
        off_axis_deg=Float32(9.0),
        twist_axis=Vec3(0.0, 1.0, 0.0),
        twist_min_deg=Float32(-25.0),
        twist_max_deg=Float32(25.0),
    )
    assert_true(hlim.hinge_allow_twist and hlim.hinge_off_axis_rad > Float32(0.15))
    fb_comp.solver.add_joint_limit(hlim)

    var bw_fb = BlobWriter()
    fb_comp.write_bin(bw_fb)
    var br_fb = BlobReader(bw_fb.data.copy())
    var fb_bin = FullBodyIkComponent.read_bin(br_fb, FullBodyIkComponent.SCHEMA_VERSION)
    assert_equal(len(fb_bin.solver.joint_limits), 1)
    assert_true(
        abs(fb_bin.solver.joint_limits[0].hinge_off_axis_rad - hlim.hinge_off_axis_rad) < Float32(1.0e-5),
        "#049: FullBodyIkComponent binary codec must roundtrip hinge_off_axis_rad",
    )
    assert_true(
        fb_bin.solver.joint_limits[0].hinge_allow_twist,
        "#049: FullBodyIkComponent binary codec must roundtrip hinge_allow_twist",
    )

    var fb_json_s = fb_comp.write_json()
    var fb_jdoc = parse_json(List[UInt8](fb_json_s.as_bytes()))
    var fb_jrt = FullBodyIkComponent.read_json(fb_jdoc, fb_jdoc.root)
    assert_equal(len(fb_jrt.solver.joint_limits), 1)
    assert_true(
        abs(fb_jrt.solver.joint_limits[0].hinge_off_axis_rad - hlim.hinge_off_axis_rad) < Float32(1.0e-4),
        "#049: FullBodyIkComponent JSON codec must roundtrip hinge_off_axis_rad",
    )
    assert_true(
        fb_jrt.solver.joint_limits[0].hinge_allow_twist,
        "#049: FullBodyIkComponent JSON codec must roundtrip hinge_allow_twist",
    )

    # Legacy v2 binary blob (without hinge_off_axis_rad/hinge_allow_twist) must decode cleanly with defaults
    var bw_v2 = BlobWriter()
    bw_v2.boolean(True); bw_v2.integer(12); bw_v2.f32(Float32(1.0e-3)); bw_v2.integer(0)
    bw_v2.vec3(Vec3()); bw_v2.f32(Float32(0.0)); bw_v2.f32(Float32(0.25)); bw_v2.f32(Float32(0.35))
    bw_v2.f32(Float32(0.18)); bw_v2.f32(Float32(0.30))
    bw_v2.u32(UInt32(1))
    bw_v2.integer(2); bw_v2.vec3(Vec3(0.0, 1.0, 0.0)); bw_v2.f32(Float32(0.5)); bw_v2.f32(Float32(0.5))
    bw_v2.f32(Float32(-0.5)); bw_v2.f32(Float32(0.5)); bw_v2.f32(Float32(0.1)); bw_v2.quat(Quat.identity())
    bw_v2.f32(Float32(1.0)); bw_v2.boolean(True); bw_v2.vec3(Vec3(1.0, 0.0, 0.0)); bw_v2.f32(Float32(0.0)); bw_v2.f32(Float32(2.2))
    bw_v2.u32(UInt32(0))
    var br_v2 = BlobReader(bw_v2.data.copy())
    var fb_v2 = FullBodyIkComponent.read_bin(br_v2, 2)
    assert_equal(len(fb_v2.solver.joint_limits), 1)
    assert_true(fb_v2.solver.joint_limits[0].is_hinge)
    assert_true(abs(fb_v2.solver.joint_limits[0].hinge_off_axis_rad) < Float32(1.0e-6))
    assert_true(not fb_v2.solver.joint_limits[0].hinge_allow_twist)

    # (e) Wire FRIG_IK_FULL_BODY, FRIG_IK_SDLS, and FRIG_IK_FABRIK chains in apply_flrig_v2_to_model_and_ik
    var rig_m = NativeModel()
    var jn_list: List[String] = [
        "hips", "spine", "chest", "head",
        "l_thigh", "l_shin", "l_foot",
        "l_upper_arm", "l_forearm", "l_hand",
        "r_upper_arm", "r_forearm", "r_hand",
    ]
    var jp_list: List[Int] = [-1, 0, 1, 2, 0, 4, 5, 2, 7, 8, 2, 10, 11]
    var jt_list: List[Vec3] = [
        Vec3(0.0, 0.95, 0.0), Vec3(0.0, 0.20, 0.0), Vec3(0.0, 0.25, 0.0), Vec3(0.0, 0.25, 0.0),
        Vec3(-0.12, -0.05, 0.0), Vec3(0.0, -0.45, 0.0), Vec3(0.0, -0.42, 0.0),
        Vec3(-0.20, 0.0, 0.0), Vec3(-0.30, 0.0, 0.0), Vec3(-0.28, 0.0, 0.0),
        Vec3(0.20, 0.0, 0.0), Vec3(0.30, 0.0, 0.0), Vec3(0.28, 0.0, 0.0),
    ]
    var rig_v2 = FrigRigDef("multi_chain_rig")
    for i in range(len(jn_list)):
        var nd = NativeNode()
        nd.name = jn_list[i]
        nd.translation = jt_list[i]
        nd.base_translation = jt_list[i]
        rig_m.nodes.append(nd^)
        rig_v2.joints.append(FrigJointDef(jn_list[i], jp_list[i], jt_list[i], Quat.identity(), Vec3(1.0, 1.0, 1.0)))
    for i in range(len(jp_list)):
        if jp_list[i] >= 0:
            rig_m.nodes[jp_list[i]].children.append(i)
        else:
            rig_m.roots.append(i)

    rig_v2.ik_chains.append(
        FrigIkChainDef("left_leg", "l_thigh", "l_shin", "l_foot", Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG)
    )
    rig_v2.ik_chains.append(
        FrigIkChainDef("left_arm_fabrik", "l_upper_arm", "l_forearm", "l_hand", Vec3(0.0, 0.0, -1.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM)
    )
    rig_v2.ik_chains.append(
        FrigIkChainDef("right_arm_sdls", "r_upper_arm", "r_forearm", "r_hand", Vec3(0.0, 0.0, -1.0), FRIG_IK_SDLS, FRIG_IK_ROLE_ARM)
    )
    rig_v2.ik_chains.append(
        FrigIkChainDef("spine_fb", "hips", "chest", "head", Vec3(0.0, 0.0, 1.0), FRIG_IK_FULL_BODY, FRIG_IK_ROLE_SPINE)
    )

    var fbik_w = FullBodyIkSolver(pelvis_node=-1)
    fbik_w.pelvis_pull_gain = Float32(0.0)
    var fp_w = FootPlantSolver()
    var applied_w = apply_flrig_v2_to_model_and_ik(rig_v2, rig_m, fbik_w, fp_w)
    assert_equal(applied_w[2], 4, "#049: apply_flrig_v2 must wire all 4 chains (TWO_BONE leg + FABRIK + SDLS + FULL_BODY)")
    assert_equal(len(fp_w.legs), 1, "#052: FootPlantSolver must receive ONLY the FRIG_IK_ROLE_LEG chain")
    assert_equal(len(fbik_w.chains), 3, "#049: FullBodyIkSolver must receive FABRIK, SDLS, and FULL_BODY chains")
    var idx_fab = fbik_w.find_chain("left_arm_fabrik")
    var idx_sdls = fbik_w.find_chain("right_arm_sdls")
    var idx_fb = fbik_w.find_chain("spine_fb")
    assert_true(idx_fab >= 0 and idx_sdls >= 0 and idx_fb >= 0)
    assert_equal(fbik_w.chains[idx_fab].chain_kind, FRIG_IK_FABRIK)
    assert_equal(fbik_w.chains[idx_sdls].chain_kind, FRIG_IK_SDLS)
    assert_equal(fbik_w.chains[idx_fb].chain_kind, FRIG_IK_FULL_BODY)

    # Execute all three wired chain kinds on a live SkeletonInstance
    var sk_w = SkeletonInstance()
    sk_w.reset_to_rest(rig_m)
    sk_w.update_matrices(rig_m)
    var res_fab = fbik_w.solve_chain(sk_w, rig_m, idx_fab, Vec3(-0.55, 1.35, 0.30), max_iters=24)
    assert_true(res_fab.max_pos_err_m < Float32(0.03), "#049: wired FRIG_IK_FABRIK chain must converge via fabrik_constrained")
    var res_sdls = fbik_w.solve_chain(sk_w, rig_m, idx_sdls, Vec3(0.55, 1.35, 0.30), max_iters=24)
    assert_true(res_sdls.max_pos_err_m < Float32(0.03), "#049: wired FRIG_IK_SDLS chain must converge via FullBodyIkSolver")
    var res_fb = fbik_w.solve_chain(sk_w, rig_m, idx_fb, Vec3(0.08, 1.62, 0.14), max_iters=24)
    assert_true(res_fb.max_pos_err_m < Float32(0.03), "#049: wired FRIG_IK_FULL_BODY chain must converge via FullBodyIkSolver")


# ---------------------------------------------------------------------------
# 17. v18-D #052: Explicit IK Chain Roles (LEG/ARM/SPINE/TAIL), Leg-Only
#     FootPlant Filtering, Humanoid Role Chains (MIA/UniRig), GLB Skin
#     Preservation in load_glb & Skip Redundant Voxel Skin in autorig unirig
# ---------------------------------------------------------------------------


def test_v18d_ik_roles_leg_only_footplant_glb_skin_and_unirig_skip() raises:
    print("  [17/17] v18-D #052 IK chain roles, leg-only FootPlant, humanoid chains, load_glb skin & unirig skip...")

    # (a) Role constants & backward-compatible .flrig v2 serialization roundtrip
    assert_equal(FRIG_IK_ROLE_AUTO, 0)
    assert_equal(FRIG_IK_ROLE_LEG, 1)
    assert_equal(FRIG_IK_ROLE_ARM, 2)
    assert_equal(FRIG_IK_ROLE_SPINE, 3)
    assert_equal(FRIG_IK_ROLE_TAIL, 4)

    var r_rt = FrigRigDef("role_rt_rig")
    r_rt.joints.append(FrigJointDef("root", -1, Vec3(0.0, 1.0, 0.0)))
    r_rt.joints.append(FrigJointDef("a", 0, Vec3(0.0, -0.4, 0.0)))
    r_rt.joints.append(FrigJointDef("b", 1, Vec3(0.0, -0.4, 0.0)))
    r_rt.ik_chains.append(FrigIkChainDef("leg_c", "root", "a", "b", Vec3(0.0, 0.0, 1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_LEG))
    r_rt.ik_chains.append(FrigIkChainDef("arm_c", "root", "a", "b", Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM))
    r_rt.ik_chains.append(FrigIkChainDef("spine_c", "root", "a", "b", Vec3(0.0, 0.0, 1.0), FRIG_IK_FULL_BODY, FRIG_IK_ROLE_SPINE))
    r_rt.ik_chains.append(FrigIkChainDef("tail_c", "root", "a", "b", Vec3(0.0, 1.0, 0.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_TAIL))
    var rt_bytes = save_flrig_bytes(r_rt)
    var r_dec = load_flrig_bytes(rt_bytes)
    assert_equal(len(r_dec.ik_chains), 4)
    assert_equal(r_dec.ik_chains[0].role, FRIG_IK_ROLE_LEG)
    assert_equal(r_dec.ik_chains[1].role, FRIG_IK_ROLE_ARM)
    assert_equal(r_dec.ik_chains[2].role, FRIG_IK_ROLE_SPINE)
    assert_equal(r_dec.ik_chains[3].role, FRIG_IK_ROLE_TAIL)

    # Craft legacy .flrig v2 binary WITHOUT trailing `IKRL` sub-blob -> must default role to FRIG_IK_ROLE_AUTO
    var bw_old = BlobWriter()
    bw_old.begin(FRIG_FOURCC, 2)
    bw_old.text("legacy_v2_no_ikrl")
    bw_old.u32(UInt32(1))
    bw_old.text("root"); bw_old.integer(-1); bw_old.vec3(Vec3()); bw_old.quat(Quat.identity()); bw_old.vec3(Vec3(1.0, 1.0, 1.0))
    bw_old.u32(UInt32(0))  # ragdoll chains
    bw_old.u32(UInt32(0))  # sockets
    bw_old.boolean(False)
    for _ in range(16):
        bw_old.f32(Float32(0.0))
    bw_old.boolean(False); bw_old.vec3(Vec3(0.0, 1.0, 0.0))
    bw_old.f32(Float32(1.0)); bw_old.f32(Float32(1.0)); bw_old.f32(Float32(-0.5)); bw_old.f32(Float32(0.5))
    bw_old.u32(UInt32(1))  # 1 ik_chain
    bw_old.text("old_ch"); bw_old.text("root"); bw_old.text("root"); bw_old.text("root")
    bw_old.vec3(Vec3(0.0, 0.0, 1.0)); bw_old.integer(FRIG_IK_TWO_BONE)
    bw_old.u32(UInt32(0))  # constraints
    bw_old.end()
    var old_dec = load_flrig_bytes(bw_old.data.copy())
    assert_equal(len(old_dec.ik_chains), 1)
    assert_equal(old_dec.ik_chains[0].role, FRIG_IK_ROLE_AUTO, "#052: legacy .flrig v2 without IKRL must default role to AUTO")

    # (b) Spatial role heuristics in `_auto_generate_reeb_ik_chains` (LEG vs ARM vs SPINE vs TAIL)
    #     and leg-only filtering in `apply_flrig_v2_to_model_and_ik`
    var reeb_rig = FrigRigDef("reeb_spatial")
    reeb_rig.joints.append(FrigJointDef("reeb_spine_0", -1, Vec3(0.0, 0.90, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_spine_1", 0, Vec3(0.0, 0.45, 0.0)))
    # Lower-extremity downward leg branch (y: 0.90 -> 0.48 -> 0.04)
    reeb_rig.joints.append(FrigJointDef("reeb_limb_leg_0", 0, Vec3(-0.15, -0.02, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_leg_1", 2, Vec3(0.0, -0.40, 0.02)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_leg_2", 3, Vec3(0.0, -0.44, -0.02)))
    # Upper-extremity lateral arm branch (y: 1.35, x: -0.20 -> -0.50 -> -0.80)
    reeb_rig.joints.append(FrigJointDef("reeb_limb_arm_0", 1, Vec3(-0.20, 0.0, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_arm_1", 5, Vec3(-0.30, 0.0, -0.02)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_arm_2", 6, Vec3(-0.30, 0.0, 0.02)))
    # Upward central neck/spine branch (y: 1.35 -> 1.55 -> 1.75)
    reeb_rig.joints.append(FrigJointDef("reeb_branch_neck_0", 1, Vec3(0.0, 0.05, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_branch_neck_1", 8, Vec3(0.0, 0.18, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_branch_neck_2", 9, Vec3(0.0, 0.17, 0.0)))
    # Fore-aft rear tail branch (y: 0.90, z: -0.15 -> -0.45 -> -0.75)
    reeb_rig.joints.append(FrigJointDef("reeb_branch_tail_0", 0, Vec3(0.0, 0.0, -0.15)))
    reeb_rig.joints.append(FrigJointDef("reeb_branch_tail_1", 11, Vec3(0.0, 0.02, -0.30)))
    reeb_rig.joints.append(FrigJointDef("reeb_branch_tail_2", 12, Vec3(0.0, 0.02, -0.30)))
    _auto_generate_reeb_ik_chains(reeb_rig)
    assert_equal(len(reeb_rig.ik_chains), 4, "#052: Reeb rig must emit 4 IK chains (leg, arm, spine, tail)")
    var got_leg = False
    var got_arm = False
    var got_spine = False
    var got_tail = False
    for ci in range(len(reeb_rig.ik_chains)):
        ref ch = reeb_rig.ik_chains[ci]
        if ch.name == "reeb_limb_leg_0_ik":
            assert_equal(ch.role, FRIG_IK_ROLE_LEG, "#052: lower-extremity Reeb limb must classify as LEG")
            got_leg = True
        elif ch.name == "reeb_limb_arm_0_ik":
            assert_equal(ch.role, FRIG_IK_ROLE_ARM, "#052: upper-extremity lateral Reeb limb must classify as ARM")
            got_arm = True
        elif ch.name == "reeb_branch_neck_0_ik":
            assert_equal(ch.role, FRIG_IK_ROLE_SPINE, "#052: upward central Reeb branch must classify as SPINE")
            got_spine = True
        elif ch.name == "reeb_branch_tail_0_ik":
            assert_equal(ch.role, FRIG_IK_ROLE_TAIL, "#052: rear Z-extending Reeb branch must classify as TAIL")
            got_tail = True
    assert_true(got_leg and got_arm and got_spine and got_tail)

    # Wire Reeb rig into apply_flrig_v2_to_model_and_ik -> ONLY the 1 LEG goes to FootPlantSolver!
    var reeb_mdl = NativeModel()
    for i in range(len(reeb_rig.joints)):
        var nd = NativeNode()
        nd.name = reeb_rig.joints[i].name
        nd.translation = reeb_rig.joints[i].translation
        nd.base_translation = nd.translation
        reeb_mdl.nodes.append(nd^)
    for i in range(len(reeb_rig.joints)):
        var p = reeb_rig.joints[i].parent_index
        if p >= 0:
            reeb_mdl.nodes[p].children.append(i)
        else:
            reeb_mdl.roots.append(i)
    var reeb_fbik = FullBodyIkSolver()
    var reeb_fp = FootPlantSolver()
    var reeb_app = apply_flrig_v2_to_model_and_ik(reeb_rig, reeb_mdl, reeb_fbik, reeb_fp)
    assert_equal(reeb_app[2], 4)
    assert_equal(len(reeb_fp.legs), 1, "#052: FootPlantSolver must receive ONLY FRIG_IK_ROLE_LEG chains (no arms/spine/tail)")
    assert_equal(len(reeb_fbik.chains), 3, "#052: ARM/SPINE/TAIL chains must route to FullBodyIkSolver")

    # (c) Humanoid IK chain emission via `detect_humanoid_roles` for `autorig unirig` / `autorig mia`
    var hum_sk = UrSkeleton()
    # Z-up humanoid skeleton matching UniRig output (converted to Y-up by ur_skeleton_to_flrig)
    var h_names: List[String] = [
        "Hips", "Spine", "Chest", "Neck", "Head",
        "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
        "RightUpperLeg", "RightLowerLeg", "RightFoot",
        "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightUpperArm", "RightLowerArm", "RightHand",
    ]
    var h_pars: List[Int] = [-1, 0, 1, 2, 3, 0, 5, 6, 0, 8, 9, 2, 11, 12, 2, 14, 15]
    # Positions in Z-up: (x, -z_yup, y_yup)
    var h_pos: List[UrVec3] = [
        UrVec3(0.0, 0.0, 0.95), UrVec3(0.0, 0.0, 1.15), UrVec3(0.0, 0.0, 1.38), UrVec3(0.0, 0.0, 1.52), UrVec3(0.0, 0.0, 1.68),
        UrVec3(-0.12, 0.0, 0.92), UrVec3(-0.12, 0.0, 0.48), UrVec3(-0.12, 0.0, 0.05),
        UrVec3(0.12, 0.0, 0.92), UrVec3(0.12, 0.0, 0.48), UrVec3(0.12, 0.0, 0.05),
        UrVec3(-0.22, 0.0, 1.38), UrVec3(-0.50, 0.0, 1.38), UrVec3(-0.76, 0.0, 1.38),
        UrVec3(0.22, 0.0, 1.38), UrVec3(0.50, 0.0, 1.38), UrVec3(0.76, 0.0, 1.38),
    ]
    for i in range(len(h_names)):
        hum_sk.names.append(h_names[i])
        hum_sk.parents.append(h_pars[i])
        hum_sk.joints.append(h_pos[i])
        hum_sk.tails.append(UrVec3(h_pos[i].x, h_pos[i].y, h_pos[i].z + Float32(0.08)))

    var ur_rig = ur_skeleton_to_flrig(hum_sk, "unirig_humanoid")
    var n_legs = 0
    var n_arms = 0
    var n_spines = 0
    for ci in range(len(ur_rig.ik_chains)):
        var r = ur_rig.ik_chains[ci].role
        if r == FRIG_IK_ROLE_LEG:
            n_legs += 1
        elif r == FRIG_IK_ROLE_ARM:
            n_arms += 1
        elif r == FRIG_IK_ROLE_SPINE:
            n_spines += 1
            assert_equal(ur_rig.ik_chains[ci].chain_kind, FRIG_IK_FULL_BODY)
    assert_equal(n_legs, 2, "#052: detect_humanoid_roles must emit 2 LEG chains on humanoid UniRig skeleton")
    assert_equal(n_arms, 2, "#052: detect_humanoid_roles must emit 2 ARM chains on humanoid UniRig skeleton")
    assert_equal(n_spines, 1, "#052: detect_humanoid_roles must emit 1 SPINE chain on humanoid UniRig skeleton")

    # Verify idempotent deduplication when called a second time
    assert_equal(auto_generate_humanoid_ik_chains(ur_rig), 0)

    # Also verify `autorig mia` fallback preserves explicit LEG roles
    var biped = NativeMesh()
    _append_box_mesh(biped, Vec3(-0.22, 0.88, -0.11), Vec3(0.22, 1.50, 0.11), segs_y=2)
    _append_box_mesh(biped, Vec3(-0.22, 0.0, -0.09), Vec3(-0.06, 0.92, 0.09), segs_y=2)
    _append_box_mesh(biped, Vec3(0.06, 0.0, -0.09), Vec3(0.22, 0.92, 0.09), segs_y=2)
    var rp_mia = eval_rig_pipe_with_mesh("autorig mia /tmp/no_such_mia_v18d 16", biped)
    assert_true(rp_mia.ok and rp_mia.has_flrig and len(rp_mia.rig.ik_chains) >= 2)
    var mia_legs = 0
    for ci in range(len(rp_mia.rig.ik_chains)):
        if rp_mia.rig.ik_chains[ci].role == FRIG_IK_ROLE_LEG:
            mia_legs += 1
    assert_equal(mia_legs, 2, "#052: autorig mia must emit 2 explicit FRIG_IK_ROLE_LEG chains")

    # (d) `load_glb` preserves existing `mdl.skins` via `extract_rig_pipe_from_native_model`
    var src_mdl = NativeModel()
    src_mdl.meshes.append(biped.copy())
    var src_nd = NativeNode(); src_nd.name = "hero_mesh"; src_nd.mesh = 0
    src_mdl.nodes.append(src_nd^)
    src_mdl.roots.append(0)
    var baked_b = bake_native_model(src_mdl)
    var tv = len(baked_b.v) // 3
    var nj_h = hum_sk.num_bones()
    var dense_h = List[Float32](length=tv * nj_h, fill=Float32(0.0))
    for vi in range(tv):
        for bi in range(8):
            dense_h[vi * nj_h + bi] = Float32(8 - ((vi + bi) % 8))
    var skinned_h = skin_baked_model(baked_b, hum_sk, dense_h, centers=True)
    var pid = Int(external_call["getpid", Int32]())
    var sk_glb_path = "/tmp/flint_v18d_skinned_" + String(pid) + ".glb"
    var sk_glb_bytes = encode_native_glb(skinned_h)
    assert_true(len(sk_glb_bytes) >= 12 and write_bytes(sk_glb_path, sk_glb_bytes))

    # Load skinned GLB directly WITHOUT `autorig` -> must preserve skin, joints, 8-inf weights, CoR & humanoid IK!
    var rp_sk = eval_rig_pipe("load_glb " + sk_glb_path)
    _ = remove_file(sk_glb_path)
    assert_true(rp_sk.ok, "#052: load_glb on skinned GLB must succeed")
    assert_true(rp_sk.has_bound_mesh and rp_sk.has_flrig, "#052: load_glb must preserve existing skin & compile .flrig")
    assert_equal(len(rp_sk.rig.joints), nj_h, "#052: load_glb must preserve all skin joints")
    assert_equal(len(rp_sk.joints), nj_h)
    assert_true(rp_sk.bound_mesh.has_extra_influences(), "#052: load_glb must preserve 8-influence skin weights")
    assert_true(rp_sk.cor_computed, "#052: load_glb must preserve/compute CoR pivots")
    assert_true(len(rp_sk.rig.ik_chains) >= 5, "#052: load_glb on humanoid skinned GLB must emit humanoid IK chains")
    # Preserved IBMs must match the GLB skin's IBMs
    assert_true(rp_sk.rig.joints[0].has_inverse_bind)
    for c in range(16):
        assert_true(
            abs(rp_sk.rig.joints[0].inverse_bind.values[c] - skinned_h.skins[0].inverse_bind[c]) < Float32(1.0e-4),
            "#052: load_glb must preserve authored GLB skin inverse-bind matrices",
        )

    # (e) `autorig unirig` skips redundant `bind_mesh_geodesic_voxel_parallel` when `voxel_skin` is used
    var rp_uni_skip = eval_rig_pipe_with_mesh("autorig unirig /tmp/no_such_unirig_v18d 16", biped)
    assert_true(rp_uni_skip.ok and rp_uni_skip.has_bound_mesh and rp_uni_skip.has_flrig)
    assert_equal(rp_uni_skip.autorig_mode, "unirig_voxel_skin")
    assert_equal(rp_uni_skip.voxel_res_used, 16)
    assert_true(rp_uni_skip.cor_computed)
    assert_true(
        not rp_uni_skip.used_parallel_dijkstra,
        "#052: autorig unirig with voxel_skin must skip redundant bind_mesh_geodesic_voxel_parallel",
    )


# ---------------------------------------------------------------------------
# 18. v19-D #049/#052 Live ECS Chain IK Dispatch, Asymmetric Hinge & v4 Codec
# ---------------------------------------------------------------------------


def _make_v19d_chain_model() -> NativeModel:
    var m = NativeModel()
    var names: List[String] = [
        "hips", "spine", "chest", "head",
        "l_upper_arm", "l_forearm", "l_hand",
        "r_upper_arm", "r_forearm", "r_hand",
        "tail_0", "tail_1", "tail_2",
    ]
    var parents: List[Int] = [-1, 0, 1, 2, 2, 4, 5, 2, 7, 8, 0, 10, 11]
    var trans: List[Vec3] = [
        Vec3(0.0, 0.95, 0.0), Vec3(0.0, 0.20, 0.0), Vec3(0.0, 0.25, 0.0), Vec3(0.0, 0.25, 0.0),
        Vec3(-0.20, 0.0, 0.0), Vec3(-0.30, 0.0, 0.0), Vec3(-0.28, 0.0, 0.0),
        Vec3(0.20, 0.0, 0.0), Vec3(0.30, 0.0, 0.0), Vec3(0.28, 0.0, 0.0),
        Vec3(0.0, 0.0, -0.15), Vec3(0.0, 0.0, -0.25), Vec3(0.0, 0.0, -0.25),
    ]
    for i in range(len(names)):
        var nd = NativeNode()
        nd.name = names[i]
        nd.translation = trans[i]
        nd.base_translation = trans[i]
        m.nodes.append(nd^)
    for i in range(len(parents)):
        if parents[i] >= 0:
            m.nodes[parents[i]].children.append(i)
        else:
            m.roots.append(i)
    return m^


def test_v19d_live_chain_ik_v4_codec_asymmetric_hinge_and_scratch() raises:
    print("  [18/20] v19-D #049/#052 live ECS chain IK dispatch, asymmetric hinge, zero-alloc scratch & v4 codec...")
    var mdl = _make_v19d_chain_model()

    # (a) Asymmetric hinge clamping in `solve_chain` (FRIG_IK_FABRIK) + zero-alloc scratch invariance
    var solver = FullBodyIkSolver(pelvis_node=0)
    solver.pelvis_pull_gain = Float32(0.0)
    solver.add_chain(
        FullBodyIkChain("l_arm_fab", 4, 5, 6, Vec3(0.0, 0.0, -1.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM)
    )
    solver.add_chain(
        FullBodyIkChain("r_arm_2b", 7, 8, 9, Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM)
    )
    solver.add_chain(
        FullBodyIkChain("tail_sdls", 10, 11, 12, Vec3(0.0, 1.0, 0.0), FRIG_IK_SDLS, FRIG_IK_ROLE_TAIL)
    )
    var d2r = _PI / Float32(180.0)
    # Asymmetric elbow hinge on l_forearm (node 5): strictly [+15 deg, +130 deg] around Y axis
    # (bend forward in +Z -> positive rotation around +Y rotates (-1,0,0) toward (0,0,+1)!)
    solver.add_joint_limit(
        JointConeLimit.make_hinge(
            bone_node=5,
            hinge_axis=Vec3(0.0, 1.0, 0.0),
            hinge_min_deg=Float32(15.0),
            hinge_max_deg=Float32(130.0),
            stiffness=Float32(0.05),
        )
    )

    var sk = SkeletonInstance()
    sk.reset_to_rest(mdl)
    sk.update_matrices(mdl)
    solver.prepare(sk.node_count)

    # Capture preallocated scratch buffer pointers BEFORE solves
    var p_rev = Int(solver._chain_rev_nodes.unsafe_ptr())
    var p_nod = Int(solver._chain_nodes.unsafe_ptr())
    var p_pts = Int(solver._chain_pts.unsafe_ptr())
    var p_rst = Int(solver._chain_rest_pts.unsafe_ptr())
    var p_con = Int(solver._chain_cone_limits.unsafe_ptr())
    var p_rot = Int(solver._chain_out_rots.unsafe_ptr())
    var p_len = Int(solver._chain_len_scratch.unsafe_ptr())
    var p_eff = Int(solver._chain_single_eff.unsafe_ptr())

    # Allowed flexion target (+Z forward bend, well inside [15 deg, 130 deg])
    var c_fab = solver.find_chain("l_arm_fab")
    var c_2b = solver.find_chain("r_arm_2b")
    var c_sdls = solver.find_chain("tail_sdls")
    var res_allow = solver.solve_chain(sk, mdl, c_fab, Vec3(-0.46, 1.40, 0.32), max_iters=24, tol=Float32(1.0e-3))
    assert_true(
        res_allow.max_pos_err_m < Float32(0.04),
        "#049: FABRIK asymmetric hinge must reach allowed flexion target (not frozen at 0.02 rad)",
    )
    var ang_allow = quat_to_scaled_angle_axis(sk.pose.r[5]).dot(Vec3(0.0, 1.0, 0.0))
    assert_true(
        ang_allow >= Float32(15.0) * d2r - Float32(1.0e-3) and ang_allow <= Float32(130.0) * d2r + Float32(1.0e-3),
        "#049: FABRIK elbow hinge must stay strictly inside asymmetric [15 deg, 130 deg]",
    )

    # Forbidden hyperextension target (-Z backward bend -> would need negative Y angle)
    sk.reset_to_rest(mdl)
    sk.update_matrices(mdl)
    _ = solver.solve_chain(sk, mdl, c_fab, Vec3(-0.50, 1.40, -0.35), max_iters=24, tol=Float32(1.0e-3))
    var ang_forbid = quat_to_scaled_angle_axis(sk.pose.r[5]).dot(Vec3(0.0, 1.0, 0.0))
    assert_true(
        ang_forbid >= Float32(15.0) * d2r - Float32(1.0e-3),
        "#049: FABRIK must clamp forbidden negative bend to hinge_min_rad (+15 deg)",
    )

    # Extreme fold target (near shoulder -> would exceed +130 deg)
    sk.reset_to_rest(mdl)
    sk.update_matrices(mdl)
    _ = solver.solve_chain(sk, mdl, c_fab, Vec3(-0.22, 1.40, 0.04), max_iters=24, tol=Float32(1.0e-3))
    var ang_max = quat_to_scaled_angle_axis(sk.pose.r[5]).dot(Vec3(0.0, 1.0, 0.0))
    assert_true(
        ang_max <= Float32(130.0) * d2r + Float32(1.0e-3),
        "#049: FABRIK must clamp extreme flexion to hinge_max_rad (+130 deg)",
    )

    # Solve analytic 2-bone and SDLS chains as well and confirm ZERO scratch reallocation
    var res_2b = solver.solve_chain(sk, mdl, c_2b, Vec3(0.50, 1.40, 0.28), max_iters=20, tol=Float32(1.0e-3))
    assert_true(res_2b.max_pos_err_m < Float32(0.02), "#049: analytic 2-bone chain must converge tightly")
    var res_sdls = solver.solve_chain(sk, mdl, c_sdls, Vec3(0.18, 1.12, -0.52), max_iters=24, tol=Float32(1.0e-3))
    assert_true(res_sdls.max_pos_err_m < Float32(0.03), "#049: SDLS chain must converge tightly")

    assert_equal(Int(solver._chain_rev_nodes.unsafe_ptr()), p_rev, "#049: _chain_rev_nodes must not reallocate")
    assert_equal(Int(solver._chain_nodes.unsafe_ptr()), p_nod, "#049: _chain_nodes must not reallocate")
    assert_equal(Int(solver._chain_pts.unsafe_ptr()), p_pts, "#049: _chain_pts must not reallocate")
    assert_equal(Int(solver._chain_rest_pts.unsafe_ptr()), p_rst, "#049: _chain_rest_pts must not reallocate")
    assert_equal(Int(solver._chain_cone_limits.unsafe_ptr()), p_con, "#049: _chain_cone_limits must not reallocate")
    assert_equal(Int(solver._chain_out_rots.unsafe_ptr()), p_rot, "#049: _chain_out_rots must not reallocate")
    assert_equal(Int(solver._chain_len_scratch.unsafe_ptr()), p_len, "#049: _chain_len_scratch must not reallocate")
    assert_equal(Int(solver._chain_single_eff.unsafe_ptr()), p_eff, "#049: _chain_single_eff must not reallocate")

    # (b) Live ECS `_sys_anim_full_body_ik` dispatching named FABRIK + TWO_BONE + SDLS + full-body look-at
    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var mid = UInt64(19049)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid, mdl.copy())
    var ent = app.world.spawn()
    _ = app.world.insert[LocalTransform](ent, LocalTransform(Vec3()))
    _ = app.world.insert[SkeletonComponent](ent, SkeletonComponent(mid))

    var fbik_c = FullBodyIkComponent(pelvis_node=0, max_iters=24, tol=Float32(1.0e-3), enabled=True)
    fbik_c.solver.pelvis_pull_gain = Float32(0.0)
    fbik_c.solver.add_chain(
        FullBodyIkChain("l_arm_fab", 4, 5, 6, Vec3(0.0, 0.0, -1.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM)
    )
    fbik_c.solver.add_chain(
        FullBodyIkChain("r_arm_2b", 7, 8, 9, Vec3(0.0, 0.0, -1.0), FRIG_IK_TWO_BONE, FRIG_IK_ROLE_ARM)
    )
    fbik_c.solver.add_chain(
        FullBodyIkChain("tail_sdls", 10, 11, 12, Vec3(0.0, 1.0, 0.0), FRIG_IK_SDLS, FRIG_IK_ROLE_TAIL)
    )
    var l_tgt = Vec3(-0.48, 1.40, 0.30)
    var r_tgt = Vec3(0.48, 1.40, 0.30)
    var t_tgt = Vec3(0.16, 1.08, -0.52)
    fbik_c.effectors.append(IkEffectorTarget.for_chain("l_arm_fab", l_tgt))
    fbik_c.effectors.append(IkEffectorTarget.for_chain("r_arm_2b", r_tgt))
    fbik_c.effectors.append(IkEffectorTarget.for_chain("tail_sdls", t_tgt))
    # Plus an unnamed full-body SDLS look-at effector on head (node 3)
    fbik_c.effectors.append(
        IkEffectorTarget.look_at(3, Vec3(0.4, 1.75, 1.0), Vec3(0.0, 0.0, 1.0), Float32(0.8), chain_root_node=1)
    )

    # (c) `FullBodyIkComponent` v4 binary + JSON roundtrip (chains + effector.chain_name) + v1/v2/v3 compat
    assert_equal(FullBodyIkComponent.SCHEMA_VERSION, 4, "#052: FullBodyIkComponent must be schema v4")
    var bw_v4 = BlobWriter()
    fbik_c.write_bin(bw_v4)
    var br_v4 = BlobReader(bw_v4.data.copy())
    var fbik_rt = FullBodyIkComponent.read_bin(br_v4, FullBodyIkComponent.SCHEMA_VERSION)
    assert_equal(len(fbik_rt.solver.chains), 3, "#052: v4 binary roundtrip must preserve all 3 chains")
    assert_equal(fbik_rt.solver.chains[0].name, "l_arm_fab")
    assert_equal(fbik_rt.solver.chains[0].chain_kind, FRIG_IK_FABRIK)
    assert_equal(fbik_rt.solver.chains[1].name, "r_arm_2b")
    assert_equal(fbik_rt.solver.chains[1].chain_kind, FRIG_IK_TWO_BONE)
    assert_equal(fbik_rt.solver.chains[2].name, "tail_sdls")
    assert_equal(fbik_rt.solver.chains[2].chain_kind, FRIG_IK_SDLS)
    assert_equal(len(fbik_rt.effectors), 4)
    assert_equal(fbik_rt.effectors[0].chain_name, "l_arm_fab")
    assert_equal(fbik_rt.effectors[1].chain_name, "r_arm_2b")
    assert_equal(fbik_rt.effectors[2].chain_name, "tail_sdls")
    assert_equal(fbik_rt.effectors[3].chain_name, "")

    var j_str = fbik_c.write_json()
    var j_doc = parse_json(List[UInt8](j_str.as_bytes()))
    var fbik_jrt = FullBodyIkComponent.read_json(j_doc, j_doc.root)
    assert_equal(len(fbik_jrt.solver.chains), 3, "#052: JSON roundtrip must preserve solver.chains")
    assert_equal(fbik_jrt.solver.chains[0].name, "l_arm_fab")
    assert_equal(fbik_jrt.effectors[0].chain_name, "l_arm_fab")
    assert_equal(fbik_jrt.effectors[3].chain_name, "")

    # Backwards-compatible v3 binary blob (no effector.chain_name, no solver.chains)
    var bw_v3 = BlobWriter()
    bw_v3.boolean(True); bw_v3.integer(16); bw_v3.f32(Float32(1.0e-3)); bw_v3.integer(0)
    bw_v3.vec3(Vec3()); bw_v3.f32(Float32(0.0)); bw_v3.f32(Float32(0.25)); bw_v3.f32(Float32(0.35))
    bw_v3.f32(Float32(0.18)); bw_v3.f32(Float32(0.30))
    bw_v3.u32(UInt32(0))  # 0 limits
    bw_v3.u32(UInt32(1))  # 1 effector (v3 layout: ends with priority, no chain_name)
    bw_v3.integer(6); bw_v3.integer(4); bw_v3.vec3(l_tgt); bw_v3.f32(Float32(1.0))
    bw_v3.quat(Quat.identity()); bw_v3.f32(Float32(0.0)); bw_v3.vec3(Vec3(0.0, 0.0, 1.0))
    bw_v3.vec3(Vec3()); bw_v3.f32(Float32(0.0)); bw_v3.boolean(False); bw_v3.boolean(False)
    bw_v3.vec3(Vec3()); bw_v3.f32(Float32(0.0)); bw_v3.integer(2)
    var br_v3 = BlobReader(bw_v3.data.copy())
    var fbik_v3 = FullBodyIkComponent.read_bin(br_v3, 3)
    assert_equal(len(fbik_v3.effectors), 1)
    assert_equal(fbik_v3.effectors[0].priority, 2)
    assert_equal(fbik_v3.effectors[0].chain_name, "")
    assert_equal(len(fbik_v3.solver.chains), 0)

    # Insert roundtripped v4 component into live ECS and step one frame
    _ = app.world.insert[FullBodyIkComponent](ent, fbik_rt^)
    app.step_one_frame(Float32(1.0 / 60.0))

    var fbik_live = app.world.get_ptr[FullBodyIkComponent](ent)
    var sk_live = app.world.get_ptr[SkeletonComponent](ent)
    assert_true(Bool(fbik_live) and Bool(sk_live))
    assert_equal(fbik_live.value()[].solves_executed, 1)
    assert_equal(
        fbik_live.value()[].chain_solves_executed,
        3,
        "#049: _sys_anim_full_body_ik must dispatch all 3 named chains through solve_chain",
    )
    var l_hand_pos = sk_live.value()[].skeleton.global_position(6)
    var r_hand_pos = sk_live.value()[].skeleton.global_position(9)
    var t_tip_pos = sk_live.value()[].skeleton.global_position(12)
    assert_true((l_hand_pos - l_tgt).length() < Float32(0.04), "#049: live ECS FABRIK chain must reach target")
    assert_true((r_hand_pos - r_tgt).length() < Float32(0.03), "#049: live ECS TWO_BONE chain must reach target")
    assert_true((t_tip_pos - t_tgt).length() < Float32(0.04), "#049: live ECS SDLS chain must reach target")
    app.shutdown()


# ---------------------------------------------------------------------------
# 19. v19-D #046 Multi-Channel Per-Bone Post-IK Deformation Stack
# ---------------------------------------------------------------------------


def test_v19d_multichannel_post_ik_correctives() raises:
    print("  [19/20] v19-D #046 multi-channel per-bone PostIkDeformationStack & Component ECS...")
    var mdl = NativeModel()
    var bnames: List[String] = ["body_mesh", "l_shoulder", "r_shoulder", "l_elbow", "l_forearm"]
    var bpar: List[Int] = [-1, 0, 0, 1, 3]
    for i in range(len(bnames)):
        var nd = NativeNode()
        nd.name = bnames[i]
        nd.base_rotation = Quat.identity()
        nd.rotation = Quat.identity()
        if i == 0:
            nd.mesh = 0
            nd.base_morph_weights = List[Float32](length=6, fill=Float32(0.0))
        mdl.nodes.append(nd^)
    for i in range(len(bpar)):
        if bpar[i] >= 0:
            mdl.nodes[bpar[i]].children.append(i)
        else:
            mdl.roots.append(i)
    var mesh0 = NativeMesh()
    mesh0.morph_count = 6
    mdl.meshes.append(mesh0^)
    mdl.morph_names = [
        String("l_sh_up"),
        String("l_sh_fwd"),
        String("r_sh_up"),
        String("l_elbow_bend"),
        String("l_forearm_twist"),
        String("facial_smile"),
    ]
    mdl.morph_weights = List[Float32](length=6, fill=Float32(0.0))

    var stack = PostIkDeformationStack(morph_node=0)
    # Driver 1: Left shoulder RBF targeting channels 0 (swing_x) & 1 (swing_z)
    var rbf_l = RbfPoseDriver(1, False)
    rbf_l.add_sculpted_pose(Float32(1.0), Float32(0.0), 0)
    rbf_l.add_sculpted_pose(Float32(0.0), Float32(1.0), 1)
    rbf_l.finalize()
    stack.add_rbf_driver(rbf_l^)
    # Driver 2: Right shoulder RBF targeting channel 2
    var rbf_r = RbfPoseDriver(2, False)
    rbf_r.add_sculpted_pose(Float32(0.9), Float32(0.0), 2)
    rbf_r.finalize()
    stack.add_rbf_driver(rbf_r^)
    # Driver 3 & 4: Linear swing (elbow -> ch 3) and axial Y twist (forearm -> ch 4)
    stack.add_swing_twist_corrective(3, 3, Float32(1.0), Float32(0.0), Float32(0.0))
    stack.add_swing_twist_corrective(4, 4, Float32(0.0), Float32(0.0), Float32(1.0))

    # Roundtrip PostIkDeformationComponent v2 (binary + JSON) & v1 compatibility
    var dc = PostIkDeformationComponent(stack^, True)
    var bw = BlobWriter()
    dc.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var dc_rt = PostIkDeformationComponent.read_bin(br, PostIkDeformationComponent.SCHEMA_VERSION)
    assert_equal(len(dc_rt.stack.rbf_drivers), 2)
    assert_equal(dc_rt.stack.correctives.count(), 2)
    assert_true(abs(dc_rt.stack.correctives.rows[1].twist - Float32(1.0)) < Float32(1.0e-5))

    var dj_s = dc.write_json()
    var dj_doc = parse_json(List[UInt8](dj_s.as_bytes()))
    var dc_jrt = PostIkDeformationComponent.read_json(dj_doc, dj_doc.root)
    assert_true(abs(dc_jrt.stack.correctives.rows[1].twist - Float32(1.0)) < Float32(1.0e-5))

    # Live ECS evaluation via AnimPlugin
    var app = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app)
    var mid = UInt64(19046)
    app.resources.get_ptr_mut[AnimAssetCache]().value()[].register_model(mid, mdl.copy())
    var ent = app.world.spawn()
    _ = app.world.insert[LocalTransform](ent, LocalTransform(Vec3()))
    var skc = SkeletonComponent(mid)
    skc.skeleton.reset_to_rest(mdl)
    # Pose all 4 bones simultaneously and seed non-driven facial channel 5 = 0.65
    skc.skeleton.pose.r[1] = quat_from_scaled_angle_axis(Vec3(1.0, 0.0, 0.0))       # l_shoulder swing_x ~ 1.0 -> ch 0
    skc.skeleton.pose.r[2] = quat_from_scaled_angle_axis(Vec3(0.9, 0.0, 0.0))       # r_shoulder swing_x ~ 0.9 -> ch 2
    skc.skeleton.pose.r[3] = quat_from_scaled_angle_axis(Vec3(0.75, 0.0, 0.0))      # l_elbow swing_x ~ 0.75 -> ch 3
    skc.skeleton.pose.r[4] = quat_from_scaled_angle_axis(Vec3(0.0, 0.80, 0.0))      # l_forearm twist_y ~ 0.80 -> ch 4
    var init_m = List[Float32](length=6, fill=Float32(0.0))
    init_m[5] = Float32(0.65)
    skc.skeleton.pose.morphs[0] = init_m^
    _ = app.world.insert[SkeletonComponent](ent, skc^)
    _ = app.world.insert[PostIkDeformationComponent](ent, dc_rt^)

    app.step_one_frame(Float32(1.0 / 60.0))

    var dc_ptr = app.world.get_ptr[PostIkDeformationComponent](ent)
    var sk_ptr = app.world.get_ptr[SkeletonComponent](ent)
    assert_true(Bool(dc_ptr) and Bool(sk_ptr))
    ref d_live = dc_ptr.value()[unsafe_offset=0]
    ref s_live = sk_ptr.value()[unsafe_offset=0]
    assert_true(
        len(d_live.morph_channel_indices) >= 4
        and len(d_live.morph_channel_indices) == len(d_live.morph_channel_weights),
        "#046: PostIkDeformationComponent must emit all 4 active corrective morph channels",
    )
    assert_true(d_live.morph_weight_by_channel(0) > Float32(0.85), "#046: ch 0 (l_sh_up) must fire")
    assert_true(d_live.morph_weight_by_channel(2) > Float32(0.85), "#046: ch 2 (r_sh_up) must fire")
    assert_true(d_live.morph_weight_by_channel(3) > Float32(0.65), "#046: ch 3 (l_elbow_bend) must fire")
    assert_true(d_live.morph_weight_by_channel(4) > Float32(0.70), "#046: ch 4 (l_forearm_twist) must fire")
    assert_true(d_live.morph_weight > Float32(0.85), "#046: scalar morph_weight summary must reflect max active weight")

    ref morphs_out = s_live.skeleton.pose.morphs[0]
    assert_equal(len(morphs_out), 6)
    assert_true(morphs_out[0] > Float32(0.85) and morphs_out[2] > Float32(0.85))
    assert_true(morphs_out[3] > Float32(0.65) and morphs_out[4] > Float32(0.70))
    assert_true(abs(morphs_out[5] - Float32(0.65)) < Float32(1.0e-5), "#046: non-driven facial channel must be preserved")

    # Frame 2: return elbow (node 3) to rest -> channel 3 must reset to 0 while ch 0, 2, 4 & facial ch 5 stay active
    app.world.get_ptr_mut[SkeletonComponent](ent).value()[].skeleton.pose.r[3] = Quat.identity()
    app.step_one_frame(Float32(1.0 / 60.0))
    var dc_f2 = app.world.get_ptr[PostIkDeformationComponent](ent).value()
    var m_f2 = app.world.get_ptr[SkeletonComponent](ent).value()[].skeleton.pose.morphs[0].copy()
    assert_true(dc_f2[].morph_weight_by_channel(3) < Float32(1.0e-4), "#046: unbent elbow must reset ch 3 to 0")
    assert_true(m_f2[3] < Float32(1.0e-4) and m_f2[0] > Float32(0.85) and m_f2[4] > Float32(0.70))
    assert_true(abs(m_f2[5] - Float32(0.65)) < Float32(1.0e-5))
    app.shutdown()

    # Direct `apply_to_model` multi-channel writeback verification
    var mdl_direct = mdl.copy()
    mdl_direct.nodes[1].rotation = quat_from_scaled_angle_axis(Vec3(1.0, 0.0, 0.0))
    mdl_direct.nodes[4].rotation = quat_from_scaled_angle_axis(Vec3(0.0, 0.85, 0.0))
    var st_direct = dc_jrt.stack.copy()
    st_direct.apply_to_model(mdl_direct)
    assert_true(mdl_direct.morph_weights[0] > Float32(0.85) and mdl_direct.morph_weights[4] > Float32(0.75))


# ---------------------------------------------------------------------------
# 20. v19-D #054 Kimodo Zero-Alloc Text Scratch & Bounded Prompt LRU Cache
# ---------------------------------------------------------------------------


def test_v19d_kimodo_zero_alloc_scratch_and_lru_cache() raises:
    print("  [20/20] v19-D #054 KimodoTextEncoder scratch reuse, GPU Q4 fallback & KimodoWorker LRU cache...")
    # (a) KimodoTextEncoder zero-alloc KimodoTextScratch + Q4/128 numeric parity + GPU fallback
    var enc = KimodoTextEncoder()
    enc.ensure_scratch(8)
    assert_equal(enc.scratch.allocations, 1)
    var p_hid = Int(enc.scratch.hidden.unsafe_ptr())
    var p_nrm = Int(enc.scratch.norm.unsafe_ptr())
    var p_q = Int(enc.scratch.q.unsafe_ptr())
    var p_k = Int(enc.scratch.k.unsafe_ptr())
    var p_v = Int(enc.scratch.v.unsafe_ptr())
    var p_att = Int(enc.scratch.attn.unsafe_ptr())
    var p_prj = Int(enc.scratch.proj.unsafe_ptr())
    var p_gt = Int(enc.scratch.mlp_gate.unsafe_ptr())
    var p_up = Int(enc.scratch.mlp_up.unsafe_ptr())
    var p_ord = Int(enc.scratch.ordered.unsafe_ptr())

    # Synthetic Q4/128 projection: tokens=2, k=128, n=16
    var tokens = 2
    var k_dim = 128
    var n_dim = 16
    var packed = List[UInt8](length=n_dim * (k_dim // 2), fill=UInt8(0))
    var scales = List[Float32](length=n_dim * (k_dim // 128), fill=Float32(0.25))
    var x_in = List[Float32](length=tokens * k_dim, fill=Float32(0.0))
    for t in range(tokens):
        for j in range(k_dim):
            x_in[t * k_dim + j] = Float32((t + 1) * ((j % 7) - 3)) * Float32(0.1)
    for row in range(n_dim):
        scales[row] = Float32(0.125) * Float32(1 + (row % 4))
        for u in range(64):
            var lo_nib = UInt8((row + u) % 16)
            var hi_nib = UInt8((row * 3 + u + 5) % 16)
            packed[row * 64 + u] = lo_nib | (hi_nib << UInt8(4))

    var out_cpu = List[Float32](length=tokens * n_dim, fill=Float32(0.0))
    enc.run_q4_linear_scratch(Int(packed.unsafe_ptr()), Int(scales.unsafe_ptr()), x_in, out_cpu, tokens, k_dim, n_dim)
    assert_equal(enc.cpu_q4_dispatches, 1)

    # Brute-force reference check on deinterleaved nibble layout
    for row in range(n_dim):
        var sc = scales[row]
        for t in range(tokens):
            var acc = Float32(0.0)
            for u in range(64):
                var pk = packed[row * 64 + u]
                var lo = Float32(Int(pk & UInt8(15))) - Float32(8.0)
                var hi = Float32(Int(pk >> UInt8(4))) - Float32(8.0)
                acc += (lo * x_in[t * k_dim + 2 * u] + hi * x_in[t * k_dim + 2 * u + 1]) * sc
            assert_true(
                abs(out_cpu[t * n_dim + row] - acc) < Float32(1.0e-3),
                "#054: run_q4_linear_scratch must match exact Q4/128 dot product",
            )

    # Second run & optional `set_use_gpu_q4(True)` must reuse scratch with zero reallocations
    var out_2 = List[Float32](length=tokens * n_dim, fill=Float32(0.0))
    _ = enc.set_use_gpu_q4(True)
    enc.run_q4_linear_scratch(Int(packed.unsafe_ptr()), Int(scales.unsafe_ptr()), x_in, out_2, tokens, k_dim, n_dim)
    for i in range(len(out_cpu)):
        assert_true(
            abs(out_2[i] - out_cpu[i]) < Float32(1.0e-3),
            "#054: GPU/CPU Q4 path must agree within float32 tolerance",
        )
    assert_equal(enc.scratch.allocations, 1, "#054: KimodoTextScratch must not reallocate for tokens <= 8")
    assert_equal(Int(enc.scratch.hidden.unsafe_ptr()), p_hid)
    assert_equal(Int(enc.scratch.norm.unsafe_ptr()), p_nrm)
    assert_equal(Int(enc.scratch.q.unsafe_ptr()), p_q)
    assert_equal(Int(enc.scratch.k.unsafe_ptr()), p_k)
    assert_equal(Int(enc.scratch.v.unsafe_ptr()), p_v)
    assert_equal(Int(enc.scratch.attn.unsafe_ptr()), p_att)
    assert_equal(Int(enc.scratch.proj.unsafe_ptr()), p_prj)
    assert_equal(Int(enc.scratch.mlp_gate.unsafe_ptr()), p_gt)
    assert_equal(Int(enc.scratch.mlp_up.unsafe_ptr()), p_up)
    assert_equal(Int(enc.scratch.ordered.unsafe_ptr()), p_ord)
    _ = packed[0]
    _ = scales[0]

    # (b) KimodoWorker bounded LRU prompt-embedding cache (default cap=16, eviction at cap=3)
    var worker_def = KimodoWorker()
    assert_equal(worker_def.max_cache_entries, 16, "#054: default KimodoWorker LRU cache capacity must be 16")

    var worker = KimodoWorker(slots=4, max_cache_entries=3)
    var dummy_enc = KimodoTextEncoder()
    var dummy_tok = KimodoTokenizer()
    worker.attach_text_encoder(dummy_enc^, dummy_tok^)

    var pool = JobPool()
    _ = pool.start(2)

    # 1. First async submission of prompt A -> MISS (acquires encoder lock once)
    var cond_a1 = KimodoConditioner(steps=6, text_guidance=Float32(3.5), spatial_guidance=Float32(2.0), seed=11)
    cond_a1.set_pending_prompt("person walks briskly forward")
    var s1 = worker.submit_async(pool, UInt64(1), cond_a1, frames=18, steps=6, seed=11)
    assert_true(s1 >= 0)
    var clip1 = worker.wait_slot(pool, s1)
    assert_true(Bool(clip1))
    assert_true(not worker.last_slot_prompt_cache_hit(s1))
    assert_equal(worker.prompt_cache_misses(), 1)
    assert_equal(worker.prompt_cache_hits(), 0)
    assert_equal(worker.prompt_cache_size(), 1)
    var enc_locks_after_miss = worker.encoder_lock_acquisitions()
    assert_equal(enc_locks_after_miss, Int64(1))

    # 2. Repeat prompt A with EDITED spatial waypoint & seed -> CACHE HIT, skips encoder completely!
    var cond_a2 = KimodoConditioner(steps=6, text_guidance=Float32(4.0), spatial_guidance=Float32(2.5), seed=29)
    cond_a2.set_pending_prompt("person walks briskly forward")
    cond_a2.add_root_waypoint(17, MbVec3(1.2, 0.92, 2.4))
    var s2 = worker.submit_async(pool, UInt64(2), cond_a2, frames=18, steps=6, seed=29)
    assert_true(s2 >= 0)
    var clip2 = worker.wait_slot(pool, s2)
    assert_true(Bool(clip2))
    assert_true(worker.last_slot_prompt_cache_hit(s2), "#054: repeated prompt with edited waypoints must hit LRU cache")
    assert_equal(worker.prompt_cache_hits(), 1)
    assert_equal(worker.prompt_cache_misses(), 1)
    assert_equal(
        worker.encoder_lock_acquisitions(),
        enc_locks_after_miss,
        "#054: LRU cache hit must skip text encoder lock completely",
    )

    # 3. Same prompt text with distinct token_ids_hash -> MISS (keyed by (prompt, token_ids_hash))
    var cond_a_tok = KimodoConditioner(steps=6, seed=31)
    var tok_ids_custom: List[Int] = [128000, 42, 99]
    var s3 = worker.submit_async(
        pool,
        UInt64(3),
        cond_a_tok,
        frames=18,
        steps=6,
        seed=31,
        pending_prompt="person walks briskly forward",
        pending_token_ids=tok_ids_custom,
    )
    assert_true(s3 >= 0)
    _ = worker.wait_slot(pool, s3)
    assert_true(not worker.last_slot_prompt_cache_hit(s3), "#054: distinct token_ids_hash must miss cache")
    assert_equal(worker.prompt_cache_misses(), 2)
    assert_equal(worker.prompt_cache_size(), 2)

    # 4. Bounded LRU eviction test (cap = 3): clear, insert A, B, C -> touch A -> insert D -> B evicted!
    worker.clear_prompt_cache()
    assert_equal(worker.prompt_cache_size(), 0)
    var misses0 = worker.prompt_cache_misses()
    var hits0 = worker.prompt_cache_hits()
    var ev0 = worker.prompt_cache_evictions()

    var ca = KimodoConditioner(steps=6); ca.set_pending_prompt("prompt alpha")
    var cb = KimodoConditioner(steps=6); cb.set_pending_prompt("prompt beta")
    var cc = KimodoConditioner(steps=6); cc.set_pending_prompt("prompt gamma")
    var cd = KimodoConditioner(steps=6); cd.set_pending_prompt("prompt delta")
    _ = worker.sample_sync(ca, frames=12, steps=6)  # miss -> [A]
    _ = worker.sample_sync(cb, frames=12, steps=6)  # miss -> [A, B]
    _ = worker.sample_sync(cc, frames=12, steps=6)  # miss -> [A, B, C]
    assert_equal(worker.prompt_cache_misses() - misses0, 3)
    assert_equal(worker.prompt_cache_size(), 3)

    # Touch A so B becomes the least-recently-used victim
    _ = worker.sample_sync(ca, frames=12, steps=6)  # hit -> B is LRU
    assert_equal(worker.prompt_cache_hits() - hits0, 1)

    # Insert D -> evicts B, keeping {A, C, D}
    _ = worker.sample_sync(cd, frames=12, steps=6)  # miss + evict B
    assert_equal(worker.prompt_cache_evictions() - ev0, 1, "#054: inserting 4th prompt at cap=3 must evict 1 LRU entry")
    assert_equal(worker.prompt_cache_size(), 3)

    # Verify A and C are still cached (hits), while B was evicted (miss)
    _ = worker.sample_sync(ca, frames=12, steps=6)  # hit
    _ = worker.sample_sync(cc, frames=12, steps=6)  # hit
    assert_equal(worker.prompt_cache_hits() - hits0, 3, "#054: A and C must remain resident after evicting B")
    var misses_before_b = worker.prompt_cache_misses()
    _ = worker.sample_sync(cb, frames=12, steps=6)  # miss (evicted!)
    assert_equal(worker.prompt_cache_misses(), misses_before_b + 1, "#054: LRU victim B must miss after eviction")
    pool.stop()


# ---------------------------------------------------------------------------
# 21. v20-D #046 Multi-Primitive `extra_morph_nodes` & `PostIkDeformationComponent` v3
# ---------------------------------------------------------------------------


def test_v20d_multi_primitive_extra_morph_nodes_and_v3_codec() raises:
    print("  [21/23] v20-D #046 multi-primitive extra_morph_nodes bind_manifest, simultaneous writes & v3 codec...")
    # Build a multi-primitive character model:
    # node 0: root_bone (no mesh)
    # node 1: torso_mesh (mesh 0, 5 morphs sharing shoulder/elbow correctives)
    # node 2: sleeves_mesh (mesh 1, 6 morphs sharing shoulder/elbow correctives + extra channel 5)
    # node 3: jacket_mesh (mesh 2, 5 morphs sharing shoulder/elbow correctives)
    # node 4: eyelid_mesh (mesh 3, 2 unrelated morphs ["blink_l", "blink_r"] -> must NOT bind)
    # node 5: l_shoulder (bone)
    # node 6: l_elbow (bone)
    var mdl = NativeModel()
    var shared_names: List[String] = [
        String("l_sh_up"),
        String("l_sh_fwd"),
        String("l_elb_bend"),
        String("l_elb_twist"),
        String("torso_smile_keep"),
    ]
    var sleeves_names = shared_names.copy()
    sleeves_names.append(String("sleeves_extra_ch5"))

    var m0 = NativeMesh(); m0.name = "torso"; m0.morph_count = 5; m0.morph_names = shared_names.copy()
    var m1 = NativeMesh(); m1.name = "sleeves"; m1.morph_count = 6; m1.morph_names = sleeves_names.copy()
    var m2 = NativeMesh(); m2.name = "jacket"; m2.morph_count = 5; m2.morph_names = shared_names.copy()
    var m3 = NativeMesh(); m3.name = "eyelids"; m3.morph_count = 2
    m3.morph_names = [String("blink_l"), String("blink_r")]
    mdl.meshes.append(m0^)
    mdl.meshes.append(m1^)
    mdl.meshes.append(m2^)
    mdl.meshes.append(m3^)
    mdl.morph_names = shared_names.copy()
    mdl.morph_weights = List[Float32](length=5, fill=Float32(0.0))

    var n_names: List[String] = [
        "root_bone", "torso_mesh", "sleeves_mesh", "jacket_mesh", "eyelid_mesh", "l_shoulder", "l_elbow"
    ]
    var n_pars: List[Int] = [-1, 0, 0, 0, 0, 0, 5]
    for i in range(len(n_names)):
        var nd = NativeNode()
        nd.name = n_names[i]
        nd.base_rotation = Quat.identity()
        nd.rotation = Quat.identity()
        if i == 1:
            nd.mesh = 0
            nd.base_morph_weights = List[Float32](length=5, fill=Float32(0.0))
        elif i == 2:
            nd.mesh = 1
            nd.base_morph_weights = List[Float32](length=6, fill=Float32(0.0))
        elif i == 3:
            nd.mesh = 2
            nd.base_morph_weights = List[Float32](length=5, fill=Float32(0.0))
        elif i == 4:
            nd.mesh = 3
            nd.base_morph_weights = List[Float32](length=2, fill=Float32(0.0))
        mdl.nodes.append(nd^)
    for i in range(len(n_pars)):
        if n_pars[i] >= 0:
            mdl.nodes[n_pars[i]].children.append(i)
        else:
            mdl.roots.append(i)

    # Author AssetManifest with RBF driver on l_shoulder -> [l_sh_up, l_sh_fwd] + corrective on l_elbow -> l_elb_bend
    var mf = AssetManifest()
    var rbf_spec = ManifestRbfDriver()
    rbf_spec.bone = "l_shoulder"
    rbf_spec.driver_bones.append("l_shoulder")
    rbf_spec.morphs.append("l_sh_up")
    rbf_spec.morphs.append("l_sh_fwd")
    var c0 = ManifestRbfCenter(); c0.swing_x = Float32(1.0); c0.target_weights = [Float32(1.0), Float32(0.0)]
    var c1 = ManifestRbfCenter(); c1.swing_z = Float32(1.0); c1.target_weights = [Float32(0.0), Float32(1.0)]
    rbf_spec.centers.append(c0^)
    rbf_spec.centers.append(c1^)
    mf.rbf_drivers.append(rbf_spec^)

    var corr_spec = ManifestCorrective("l_elb_bend", "l_elbow", Float32(1.0), Float32(0.0))
    mf.correctives.append(corr_spec^)

    var stack = PostIkDeformationStack()
    var bound_n = stack.bind_manifest(mdl, 20046, mf)
    assert_equal(bound_n, 2, "#046: bind_manifest must bind 1 RBF driver + 1 swing corrective")
    assert_equal(stack.morph_node, 1, "#046: primary morph_node must resolve to first matching mesh node (1)")
    assert_equal(
        len(stack.extra_morph_nodes),
        2,
        "#046: bind_manifest must populate extra_morph_nodes for sibling morph primitives [2, 3] (excluding unrelated eyelids 4)",
    )
    assert_equal(stack.extra_morph_nodes[0], 2)
    assert_equal(stack.extra_morph_nodes[1], 3)
    assert_equal(
        stack._required_morph_count(mdl),
        6,
        "#046: _required_morph_count must incorporate extra_morph_nodes (node 2 has 6 morphs > primary node 1's 5)",
    )

    # Verify PostIkDeformationComponent v3 binary & JSON roundtrip + v1/v2 backwards compat
    assert_equal(PostIkDeformationComponent.SCHEMA_VERSION, 3, "#046: PostIkDeformationComponent must be schema v3")
    var dc = PostIkDeformationComponent(stack^, True)
    var bw_v3 = BlobWriter()
    dc.write_bin(bw_v3)
    var br_v3 = BlobReader(bw_v3.data.copy())
    var dc_rt = PostIkDeformationComponent.read_bin(br_v3, PostIkDeformationComponent.SCHEMA_VERSION)
    assert_equal(dc_rt.stack.morph_node, 1)
    assert_equal(len(dc_rt.stack.extra_morph_nodes), 2, "#046: v3 bin roundtrip must preserve extra_morph_nodes")
    assert_equal(dc_rt.stack.extra_morph_nodes[0], 2)
    assert_equal(dc_rt.stack.extra_morph_nodes[1], 3)

    var j_str = dc.write_json()
    var j_doc = parse_json(List[UInt8](j_str.as_bytes()))
    var dc_jrt = PostIkDeformationComponent.read_json(j_doc, j_doc.root)
    assert_equal(dc_jrt.stack.morph_node, 1)
    assert_equal(len(dc_jrt.stack.extra_morph_nodes), 2, "#046: v3 JSON roundtrip must preserve extra_morph_nodes")
    assert_equal(dc_jrt.stack.extra_morph_nodes[0], 2)
    assert_equal(dc_jrt.stack.extra_morph_nodes[1], 3)

    # Backwards-compatible v2 binary blob (no extra_morph_nodes tail)
    var bw_v2 = BlobWriter()
    bw_v2.boolean(True); bw_v2.integer(1)
    bw_v2.u32(UInt32(0)); bw_v2.u32(UInt32(0)); bw_v2.u32(UInt32(1))
    bw_v2.integer(6); bw_v2.integer(2); bw_v2.f32(Float32(1.0)); bw_v2.f32(Float32(0.0)); bw_v2.f32(Float32(0.5))
    var br_v2 = BlobReader(bw_v2.data.copy())
    var dc_v2 = PostIkDeformationComponent.read_bin(br_v2, 2)
    assert_equal(dc_v2.stack.morph_node, 1)
    assert_equal(len(dc_v2.stack.extra_morph_nodes), 0, "#046: v2 blob must decode cleanly with empty extra_morph_nodes")
    assert_true(abs(dc_v2.stack.correctives.rows[0].twist - Float32(0.5)) < Float32(1.0e-5))

    # Backwards-compatible v1 binary blob (no twist, no extra_morph_nodes)
    var bw_v1 = BlobWriter()
    bw_v1.boolean(True); bw_v1.integer(1)
    bw_v1.u32(UInt32(0)); bw_v1.u32(UInt32(0)); bw_v1.u32(UInt32(1))
    bw_v1.integer(6); bw_v1.integer(2); bw_v1.f32(Float32(1.0)); bw_v1.f32(Float32(0.0))
    var br_v1 = BlobReader(bw_v1.data.copy())
    var dc_v1 = PostIkDeformationComponent.read_bin(br_v1, 1)
    assert_equal(len(dc_v1.stack.extra_morph_nodes), 0)
    assert_true(abs(dc_v1.stack.correctives.rows[0].twist) < Float32(1.0e-6))

    # Simultaneous corrective writes across primary morph_node (1) AND extra_morph_nodes (2, 3),
    # while preserving independent non-driven channels on each primitive!
    var sk = SkeletonInstance()
    sk.reset_to_rest(mdl)
    sk.pose.r[5] = quat_from_scaled_angle_axis(Vec3(1.0, 0.0, 0.0))   # l_shoulder swing_x ~ 1.0 -> ch 0
    sk.pose.r[6] = quat_from_scaled_angle_axis(Vec3(0.8, 0.0, 0.0))   # l_elbow swing_x ~ 0.8 -> ch 2
    var seed1 = List[Float32](length=6, fill=Float32(0.0)); seed1[4] = Float32(0.65)
    var seed2 = List[Float32](length=6, fill=Float32(0.0)); seed2[4] = Float32(0.25); seed2[5] = Float32(0.42)
    sk.pose.morphs[1] = seed1^
    sk.pose.morphs[2] = seed2^
    dc_rt.stack.apply_to_skeleton(sk, mdl)

    assert_true(1 in sk.pose.morphs and 2 in sk.pose.morphs and 3 in sk.pose.morphs)
    assert_equal(len(sk.pose.morphs[4]), 2, "#046: unrelated eyelid node 4 must keep its 2-channel rest weights untouched")
    assert_true(
        abs(sk.pose.morphs[4][0]) < Float32(1.0e-6) and abs(sk.pose.morphs[4][1]) < Float32(1.0e-6),
        "#046: unrelated eyelid node 4 must receive zero corrective writeback",
    )
    ref m_n1 = sk.pose.morphs[1]
    ref m_n2 = sk.pose.morphs[2]
    ref m_n3 = sk.pose.morphs[3]
    assert_true(m_n1[0] > Float32(0.85) and m_n1[2] > Float32(0.70), "#046: primary primitive must receive correctives")
    assert_true(m_n2[0] > Float32(0.85) and m_n2[2] > Float32(0.70), "#046: extra primitive 2 must receive correctives")
    assert_true(m_n3[0] > Float32(0.85) and m_n3[2] > Float32(0.70), "#046: extra primitive 3 must receive correctives")
    assert_true(abs(m_n1[4] - Float32(0.65)) < Float32(1.0e-5), "#046: node 1 undriven ch 4 must be preserved")
    assert_true(abs(m_n2[4] - Float32(0.25)) < Float32(1.0e-5), "#046: node 2 undriven ch 4 must be preserved independently")
    assert_true(abs(m_n2[5] - Float32(0.42)) < Float32(1.0e-5), "#046: node 2 undriven ch 5 must be preserved independently")
    assert_true(abs(m_n3[4]) < Float32(1.0e-5), "#046: node 3 must not inherit node 1's undriven ch 4")

    # Direct `apply_to_model` multi-primitive sync
    var mdl_d = mdl.copy()
    mdl_d.nodes[5].rotation = quat_from_scaled_angle_axis(Vec3(1.0, 0.0, 0.0))
    mdl_d.nodes[6].rotation = quat_from_scaled_angle_axis(Vec3(0.8, 0.0, 0.0))
    dc_jrt.stack.apply_to_model(mdl_d)
    assert_true(mdl_d.morph_weights[0] > Float32(0.85) and mdl_d.morph_weights[2] > Float32(0.70))
    assert_true(mdl_d.nodes[1].morph_weights[0] > Float32(0.85) and mdl_d.nodes[2].morph_weights[0] > Float32(0.85))
    assert_true(mdl_d.nodes[3].morph_weights[2] > Float32(0.70))


# ---------------------------------------------------------------------------
# 22. v20-D #049 `.flrig` v2 `HJNT` Hinge Persistence & Full Planar FABRIK
# ---------------------------------------------------------------------------


def test_v20d_flrig_hjnt_hinge_persistence_and_planar_fabrik() raises:
    print("  [22/23] v20-D #049 .flrig v2 HJNT hinge persistence -> apply_flrig_v2 & full planar FABRIK...")
    var d2r = _PI / Float32(180.0)

    # 1. Author a 3-segment planar arm in `.flrig` v2 with explicit hinge parameters (`HJNT`)
    #    shoulder(0) -> upper(1) -> elbow(2) -> wrist(3) along +X, all hinges around +Z (XY plane)
    var rig = FrigRigDef("planar_arm_hjnt")
    var j0 = FrigJointDef("shoulder", -1, Vec3(0.0, 1.0, 0.0))
    j0.set_hinge_limits(Vec3(0.0, 0.0, 1.0), Float32(-60.0) * d2r, Float32(120.0) * d2r, Float32(0.0), False)
    var j1 = FrigJointDef("elbow", 0, Vec3(0.5, 0.0, 0.0))
    j1.set_hinge_limits(Vec3(0.0, 0.0, 1.0), Float32(10.0) * d2r, Float32(135.0) * d2r, Float32(0.0), False)
    var j2 = FrigJointDef("forearm_twist", 1, Vec3(0.5, 0.0, 0.0))
    j2.set_hinge_limits(
        Vec3(0.0, 0.0, 1.0),
        Float32(-15.0) * d2r,
        Float32(90.0) * d2r,
        Float32(0.08),
        True,
        Vec3(1.0, 0.0, 0.0),
        Float32(-0.5),
        Float32(0.5),
    )
    var j3 = FrigJointDef("wrist", 2, Vec3(0.4, 0.0, 0.0))
    rig.joints.append(j0^)
    rig.joints.append(j1^)
    rig.joints.append(j2^)
    rig.joints.append(j3^)
    rig.ik_chains.append(
        FrigIkChainDef("arm_fabrik", "shoulder", "elbow", "wrist", Vec3(0.0, 1.0, 0.0), FRIG_IK_FABRIK, FRIG_IK_ROLE_ARM)
    )
    rig.compute_inverse_bind_matrices()

    # Roundtrip `.flrig` v2 with `HJNT` sub-blob
    var blob = save_flrig_bytes(rig)
    # Confirm `HJNT` FourCC tag is present in the serialized buffer
    var hj_b0 = UInt8(FRIG_HINGE_JOINTS_FOURCC & UInt32(0xFF))
    var hj_b1 = UInt8((FRIG_HINGE_JOINTS_FOURCC >> UInt32(8)) & UInt32(0xFF))
    var hj_b2 = UInt8((FRIG_HINGE_JOINTS_FOURCC >> UInt32(16)) & UInt32(0xFF))
    var hj_b3 = UInt8((FRIG_HINGE_JOINTS_FOURCC >> UInt32(24)) & UInt32(0xFF))
    var found_hjnt = False
    for bi in range(len(blob) - 3):
        if blob[bi] == hj_b0 and blob[bi + 1] == hj_b1 and blob[bi + 2] == hj_b2 and blob[bi + 3] == hj_b3:
            found_hjnt = True
            break
    assert_true(found_hjnt, "#049: save_flrig_bytes must emit optional HJNT sub-blob when hinge joints exist")

    var rig_rt = load_flrig_bytes(blob)
    assert_equal(len(rig_rt.joints), 4)
    assert_true(rig_rt.joints[0].is_hinge and rig_rt.joints[1].is_hinge and rig_rt.joints[2].is_hinge)
    assert_true(not rig_rt.joints[3].is_hinge)
    assert_true((rig_rt.joints[1].hinge_axis - Vec3(0.0, 0.0, 1.0)).length() < Float32(1.0e-5))
    assert_true(abs(rig_rt.joints[1].hinge_min_rad - Float32(10.0) * d2r) < Float32(1.0e-5))
    assert_true(abs(rig_rt.joints[1].hinge_max_rad - Float32(135.0) * d2r) < Float32(1.0e-5))
    assert_true(abs(rig_rt.joints[1].hinge_off_axis_rad) < Float32(1.0e-6))
    assert_true(not rig_rt.joints[1].hinge_allow_twist)
    assert_true(abs(rig_rt.joints[2].hinge_off_axis_rad - Float32(0.08)) < Float32(1.0e-5))
    assert_true(rig_rt.joints[2].hinge_allow_twist)
    assert_equal(rig_rt.ik_chains[0].role, FRIG_IK_ROLE_ARM)

    # Backwards compatibility: `.flrig` v2 without any hinge joints omits `HJNT` and loads cleanly
    var rig_no_h = FrigRigDef("no_hinge_v2")
    var nh0 = FrigJointDef("root", -1, Vec3(0.0, 0.0, 0.0))
    var nh1 = FrigJointDef("child", 0, Vec3(0.0, 0.5, 0.0))
    nh1.set_dof_limits(Float32(1.0), Float32(1.0), Float32(-0.5), Float32(0.5))
    rig_no_h.joints.append(nh0^)
    rig_no_h.joints.append(nh1^)
    var blob_no_h = save_flrig_bytes(rig_no_h)
    var found_hjnt_no = False
    for bi in range(len(blob_no_h) - 3):
        if blob_no_h[bi] == 72 and blob_no_h[bi + 1] == 74 and blob_no_h[bi + 2] == 78 and blob_no_h[bi + 3] == 84:
            found_hjnt_no = True
            break
    assert_true(not found_hjnt_no, "#049: non-hinge v2 rigs must omit HJNT for compact backward-compatible blobs")
    var rig_no_h_rt = load_flrig_bytes(blob_no_h)
    assert_true(not rig_no_h_rt.joints[0].is_hinge and not rig_no_h_rt.joints[1].is_hinge)

    # 2. Wire persisted `HJNT` rig into NativeModel + FullBodyIkSolver via `apply_flrig_v2_to_model_and_ik`
    #    Use a pure 3-hinge strict planar arm (j0, j1, j2 all strict Z hinges) for planar FABRIK verification
    var planar_rig = rig_rt.copy()
    planar_rig.joints[2].set_hinge_limits(Vec3(0.0, 0.0, 1.0), Float32(5.0) * d2r, Float32(120.0) * d2r, Float32(0.0), False)
    var planar_rt = load_flrig_bytes(save_flrig_bytes(planar_rig))

    var mdl = NativeModel()
    for ji in range(len(planar_rt.joints)):
        var nd = NativeNode()
        nd.name = planar_rt.joints[ji].name
        nd.translation = planar_rt.joints[ji].translation
        nd.base_translation = nd.translation
        mdl.nodes.append(nd^)
    for ji in range(len(planar_rt.joints)):
        var p = planar_rt.joints[ji].parent_index
        if p >= 0:
            mdl.nodes[p].children.append(ji)
        else:
            mdl.roots.append(ji)

    var fbik = FullBodyIkSolver(pelvis_node=0)
    var fp = FootPlantSolver()
    var applied = apply_flrig_v2_to_model_and_ik(planar_rt, mdl, fbik, fp)
    assert_equal(applied[1], 3, "#049: apply_flrig_v2_to_model_and_ik must wire all 3 hinge DOF limits")
    assert_equal(applied[2], 1, "#049: apply_flrig_v2_to_model_and_ik must wire the FABRIK arm chain")
    assert_equal(len(fbik.joint_limits), 3)
    assert_true(
        fbik.joint_limits[0].is_hinge and fbik.joint_limits[1].is_hinge and fbik.joint_limits[2].is_hinge,
        "#049: apply_flrig_v2_to_model_and_ik must preserve is_hinge=True from HJNT (never force False!)",
    )
    assert_true(abs(fbik.joint_limits[1].hinge_min_rad - Float32(10.0) * d2r) < Float32(1.0e-5))
    assert_true(abs(fbik.joint_limits[1].hinge_max_rad - Float32(135.0) * d2r) < Float32(1.0e-5))

    # 3. Planar FABRIK convergence across ALL iterations (backward + forward planar projection):
    var sk = SkeletonInstance()
    sk.reset_to_rest(mdl)
    sk.update_matrices(mdl)
    fbik.prepare(sk.node_count)
    var p_uloc = Int(fbik._chain_u_local.unsafe_ptr())
    var p_wrot = Int(fbik._chain_world_rots.unsafe_ptr())
    var p_lrot = Int(fbik._chain_local_rots.unsafe_ptr())
    var c_idx = fbik.find_chain("arm_fabrik")
    assert_true(c_idx >= 0)

    # (a) Reachable in-plane target (XY plane, Z = 0): must converge tightly and stay strictly in-plane
    var tgt_inplane = Vec3(0.65, 1.75, 0.0)
    var r_in = fbik.solve_chain(sk, mdl, c_idx, tgt_inplane, max_iters=32, tol=Float32(1.0e-3))
    assert_true(r_in.max_pos_err_m < Float32(0.01), "#049: planar FABRIK must converge tightly to in-plane target")
    for ji in range(4):
        assert_true(
            abs(sk.global_position(ji).z) < Float32(1.0e-4),
            "#049: all planar hinge FABRIK joints must remain strictly in Z=0 plane",
        )
    for ji in range(3):
        var aa = quat_to_scaled_angle_axis(sk.pose.r[ji])
        assert_true(abs(aa.x) < Float32(1.0e-4) and abs(aa.y) < Float32(1.0e-4), "#049: hinge rotation must have zero out-of-plane X/Y components")
        assert_true(
            aa.z >= fbik.joint_limits[ji].hinge_min_rad - Float32(1.0e-3)
            and aa.z <= fbik.joint_limits[ji].hinge_max_rad + Float32(1.0e-3),
            "#049: hinge angle must stay strictly within [hinge_min_rad, hinge_max_rad]",
        )

    # (b) Out-of-plane 3D target (pushed +0.45m in Z): must converge to exact XY projection with ZERO Z drift!
    sk.reset_to_rest(mdl)
    sk.update_matrices(mdl)
    var tgt_offplane = Vec3(0.65, 1.75, 0.45)
    _ = fbik.solve_chain(sk, mdl, c_idx, tgt_offplane, max_iters=32, tol=Float32(1.0e-3))
    var end_off = sk.global_position(3)
    var inplane_err = (Vec3(end_off.x, end_off.y, Float32(0.0)) - Vec3(tgt_offplane.x, tgt_offplane.y, Float32(0.0))).length()
    assert_true(inplane_err < Float32(0.015), "#049: off-plane target must converge to exact in-plane projection")
    for ji in range(4):
        assert_true(abs(sk.global_position(ji).z) < Float32(1.0e-4), "#049: off-plane target must induce zero Z drift")
    for ji in range(3):
        var aa = quat_to_scaled_angle_axis(sk.pose.r[ji])
        assert_true(abs(aa.x) < Float32(1.0e-4) and abs(aa.y) < Float32(1.0e-4))
        assert_true(
            aa.z >= fbik.joint_limits[ji].hinge_min_rad - Float32(1.0e-3)
            and aa.z <= fbik.joint_limits[ji].hinge_max_rad + Float32(1.0e-3),
        )

    # (c) Zero-allocation scratch invariance for new planar FABRIK scratch buffers
    assert_equal(Int(fbik._chain_u_local.unsafe_ptr()), p_uloc)
    assert_equal(Int(fbik._chain_world_rots.unsafe_ptr()), p_wrot)
    assert_equal(Int(fbik._chain_local_rots.unsafe_ptr()), p_lrot)


# ---------------------------------------------------------------------------
# 23. v20-D #052 Multi-Skin Joint Remapping & Unified MIA Extraction
# ---------------------------------------------------------------------------


def test_v20d_multi_skin_joint_remapping_and_mia_preservation() raises:
    print("  [23/23] v20-D #052 multi-skin (len(skins)==2) GLB remapping & MIA IBM/Reeb IK preservation...")
    # 1. Build a 2-skin NativeModel with overlapping + disjoint joints and custom IBMs
    # Nodes: 0=pelvis, 1=spine(par 0), 2=arm(par 1), 3=cape_0(par 1), 4=cape_1(par 3), 5=body_nd, 6=cape_nd
    var mdl = NativeModel()
    var j_names: List[String] = ["pelvis", "spine", "arm", "cape_0", "cape_1"]
    var j_pos: List[Vec3] = [
        Vec3(0.0, 0.9, 0.0),
        Vec3(0.0, 0.4, 0.0),
        Vec3(0.35, 0.0, 0.0),
        Vec3(0.0, 0.0, -0.2),
        Vec3(0.0, -0.4, -0.1),
    ]
    var j_pars: List[Int] = [-1, 0, 1, 1, 3]
    for i in range(5):
        var nd = NativeNode()
        nd.name = j_names[i]
        nd.translation = j_pos[i]
        nd.base_translation = j_pos[i]
        mdl.nodes.append(nd^)
    for i in range(5):
        if j_pars[i] >= 0:
            mdl.nodes[j_pars[i]].children.append(i)
        else:
            mdl.roots.append(i)

    # Skin 0 ("body_skin"): joints [0, 1, 2] with distinctive custom IBMs
    var sk0 = NativeSkin()
    sk0.name = "body_skin"
    sk0.joints = [0, 1, 2]
    for k in range(3):
        var ib = Mat4()
        ib.values[12] = Float32(-10.0 - Float32(k))
        ib.values[13] = Float32(-20.0 - Float32(k))
        ib.values[14] = Float32(-30.0 - Float32(k))
        for c in range(16):
            sk0.inverse_bind.append(ib.values[c])
    mdl.skins.append(sk0^)

    # Skin 1 ("cape_skin"): joints [1, 3, 4] (shares node 1, adds unique nodes 3 & 4!) with distinctive IBMs
    var sk1 = NativeSkin()
    sk1.name = "cape_skin"
    sk1.joints = [1, 3, 4]
    for k in range(3):
        var ib = Mat4()
        ib.values[12] = Float32(-50.0 - Float32(k))
        ib.values[13] = Float32(-60.0 - Float32(k))
        ib.values[14] = Float32(-70.0 - Float32(k))
        for c in range(16):
            sk1.inverse_bind.append(ib.values[c])
    mdl.skins.append(sk1^)
    assert_equal(len(mdl.skins), 2)

    # Mesh 0 (body, skin 0): 3 verts weighted to skin0 local joints [0, 1, 2] -> unified [0, 1, 2]
    var m_body = NativeMesh()
    m_body.name = "body_prim"
    m_body.skin = 0
    m_body.positions = [
        Float32(0.0), Float32(0.9), Float32(0.0),
        Float32(0.1), Float32(1.3), Float32(0.0),
        Float32(0.35), Float32(1.3), Float32(0.0),
    ]
    m_body.indices = [0, 1, 2]
    m_body.joints = [
        UInt16(0), UInt16(1), UInt16(0), UInt16(0),
        UInt16(1), UInt16(2), UInt16(0), UInt16(0),
        UInt16(2), UInt16(1), UInt16(0), UInt16(0),
    ]
    m_body.weights = [
        Float32(0.8), Float32(0.2), Float32(0.0), Float32(0.0),
        Float32(0.7), Float32(0.3), Float32(0.0), Float32(0.0),
        Float32(0.9), Float32(0.1), Float32(0.0), Float32(0.0),
    ]
    mdl.meshes.append(m_body^)

    # Mesh 1 (cape, skin 1): 3 verts weighted to skin1 local joints [0, 1, 2] (nodes [1, 3, 4]!) -> MUST remap to unified [1, 3, 4]!
    var m_cape = NativeMesh()
    m_cape.name = "cape_prim"
    m_cape.skin = 1
    m_cape.positions = [
        Float32(0.0), Float32(1.2), Float32(-0.2),
        Float32(0.1), Float32(0.9), Float32(-0.25),
        Float32(-0.1), Float32(0.7), Float32(-0.3),
    ]
    m_cape.indices = [0, 1, 2]
    m_cape.joints = [
        UInt16(0), UInt16(1), UInt16(0), UInt16(0),
        UInt16(1), UInt16(2), UInt16(0), UInt16(0),
        UInt16(2), UInt16(1), UInt16(0), UInt16(0),
    ]
    m_cape.weights = [
        Float32(0.6), Float32(0.4), Float32(0.0), Float32(0.0),
        Float32(0.5), Float32(0.5), Float32(0.0), Float32(0.0),
        Float32(0.7), Float32(0.3), Float32(0.0), Float32(0.0),
    ]
    m_cape.joints_extra = [
        UInt16(2), UInt16(0), UInt16(0), UInt16(0),
        UInt16(0), UInt16(0), UInt16(0), UInt16(0),
        UInt16(0), UInt16(0), UInt16(0), UInt16(0),
    ]
    m_cape.weights_extra = [
        Float32(0.05), Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
        Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0),
    ]
    mdl.meshes.append(m_cape^)

    var nd_body = NativeNode(); nd_body.name = "body_nd"; nd_body.mesh = 0; nd_body.skin = 0
    var nd_cape = NativeNode(); nd_cape.name = "cape_nd"; nd_cape.mesh = 1; nd_cape.skin = 1
    mdl.nodes.append(nd_body^); mdl.roots.append(5)
    mdl.nodes.append(nd_cape^); mdl.roots.append(6)

    # (a) Direct extraction via `extract_rig_pipe_from_native_model`
    var bones = List[RigBoneSegment]()
    var rig = FrigRigDef()
    var rp = RigPipeResult()
    assert_true(extract_rig_pipe_from_native_model(mdl, "multi_hero", bones, rig, rp))
    assert_equal(len(rig.joints), 5, "#052: 2 skins [0,1,2] + [1,3,4] must merge to 5 unique unified joints")
    assert_equal(rig.joints[0].name, "pelvis")
    assert_equal(rig.joints[1].name, "spine")
    assert_equal(rig.joints[2].name, "arm")
    assert_equal(rig.joints[3].name, "cape_0")
    assert_equal(rig.joints[4].name, "cape_1")
    assert_equal(rig.joints[3].parent_index, 1, "#052: cape_0 parent must resolve to unified spine index 1")
    assert_equal(rig.joints[4].parent_index, 3, "#052: cape_1 parent must resolve to unified cape_0 index 3")

    # Verify ALL 5 custom IBMs preserved across BOTH skins (skins[0] for 0..2, skins[1] for 3..4)
    assert_true(abs(rig.joints[0].inverse_bind.values[12] - Float32(-10.0)) < Float32(1.0e-4))
    assert_true(abs(rig.joints[1].inverse_bind.values[12] - Float32(-11.0)) < Float32(1.0e-4))
    assert_true(abs(rig.joints[2].inverse_bind.values[12] - Float32(-12.0)) < Float32(1.0e-4))
    assert_true(abs(rig.joints[3].inverse_bind.values[12] - Float32(-51.0)) < Float32(1.0e-4), "#052: skin[1] cape_0 IBM must be preserved")
    assert_true(abs(rig.joints[4].inverse_bind.values[12] - Float32(-52.0)) < Float32(1.0e-4), "#052: skin[1] cape_1 IBM must be preserved")

    # Verify vertex joint indices: body verts [0..2] stay [0,1,2]; cape verts [3..5] remap [0,1,2] -> [1,3,4]!
    assert_equal(rp.bound_mesh.vertex_count(), 6)
    assert_equal(Int(rp.bound_mesh.joints[0 * 4 + 0]), 0)
    assert_equal(Int(rp.bound_mesh.joints[2 * 4 + 0]), 2)
    assert_equal(Int(rp.bound_mesh.joints[3 * 4 + 0]), 1, "#052: cape vert 0 local joint 0 (spine) must remap to unified 1")
    assert_equal(Int(rp.bound_mesh.joints[3 * 4 + 1]), 3, "#052: cape vert 0 local joint 1 (cape_0) must remap to unified 3")
    assert_equal(Int(rp.bound_mesh.joints[4 * 4 + 0]), 3, "#052: cape vert 1 local joint 1 (cape_0) must remap to unified 3")
    assert_equal(Int(rp.bound_mesh.joints[4 * 4 + 1]), 4, "#052: cape vert 1 local joint 2 (cape_1) must remap to unified 4")
    assert_equal(Int(rp.bound_mesh.joints[5 * 4 + 0]), 4, "#052: cape vert 2 local joint 2 (cape_1) must remap to unified 4")
    assert_equal(
        Int(rp.bound_mesh.joints_extra[3 * 4 + 0]),
        4,
        "#052: cape extra-influence local joint 2 (cape_1) must remap to unified 4",
    )
    assert_true(rp.cor_computed, "#052: unified multi-skin mesh must compute CoR pivots")

    # (b) Full GLB roundtrip: encode 2-skin GLB -> `load_glb | save_glb` -> parse_native_glb
    var in_glb = "/tmp/flint_v20d_multiskin_in.glb"
    var out_glb = "/tmp/flint_v20d_multiskin_out.glb"
    var glb_in_bytes = encode_native_glb(mdl)
    assert_true(write_bytes(in_glb, glb_in_bytes))
    var rp_glb = eval_rig_pipe("load_glb " + in_glb + " | save_glb " + out_glb)
    assert_true(rp_glb.ok, "#052: load_glb | save_glb on 2-skin GLB must succeed")
    assert_equal(len(rp_glb.rig.joints), 5)
    var out_bytes = read_bytes(out_glb)
    assert_true(len(out_bytes) > 64)
    var out_mdl = parse_native_glb(out_bytes)
    assert_equal(len(out_mdl.skins), 1)
    assert_equal(len(out_mdl.skins[0].joints), 5, "#052: exported unified GLB must preserve all 5 joints")
    assert_true(abs(out_mdl.skins[0].inverse_bind[3 * 16 + 12] - Float32(-51.0)) < Float32(1.0e-3))
    assert_true(abs(out_mdl.skins[0].inverse_bind[4 * 16 + 12] - Float32(-52.0)) < Float32(1.0e-3))
    assert_equal(Int(out_mdl.meshes[0].joints[3 * 4 + 0]), 1)
    assert_equal(Int(out_mdl.meshes[0].joints[3 * 4 + 1]), 3)
    assert_equal(Int(out_mdl.meshes[0].joints[5 * 4 + 0]), 4)
    _ = remove_file(in_glb)
    _ = remove_file(out_glb)

    # 2. MIA `inverse_bind` & Reeb-graph IK chain preservation via deduplicated `extract_rig_pipe_from_native_model`
    var mia_mdl = NativeModel()
    var mia_mesh = NativeMesh()
    mia_mesh.name = "mia_body"
    mia_mesh.skin = 0
    mia_mesh.positions = [
        Float32(0.0), Float32(0.9), Float32(0.0),
        Float32(0.1), Float32(1.4), Float32(0.0),
        Float32(-0.1), Float32(0.1), Float32(0.0),
    ]
    mia_mesh.indices = [0, 1, 2]
    mia_mesh.joints = [UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0), UInt16(0)]
    mia_mesh.weights = [Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    mia_mdl.meshes.append(mia_mesh^)
    var m_nd = NativeNode(); m_nd.name = "mia_mesh_nd"; m_nd.mesh = 0; m_nd.skin = 0
    mia_mdl.nodes.append(m_nd^); mia_mdl.roots.append(0)

    # Populate canonical 52-joint MIA skeleton (exact mia_joint_names() order) via `mia_add_skeleton`
    var jpos_mia = List[Vec3](length=MIA_JOINTS, fill=Vec3(0.0, 1.0, 0.0))
    jpos_mia[0] = Vec3(0.0, 0.95, 0.0)     # Hips
    jpos_mia[1] = Vec3(0.0, 1.10, 0.0)     # Spine
    jpos_mia[2] = Vec3(0.0, 1.25, 0.0)     # Spine1
    jpos_mia[3] = Vec3(0.0, 1.40, 0.0)     # Spine2 (Chest)
    jpos_mia[4] = Vec3(0.0, 1.55, 0.0)     # Neck
    jpos_mia[5] = Vec3(0.0, 1.68, 0.0)     # Head
    jpos_mia[6] = Vec3(-0.08, 1.42, 0.0)   # LeftShoulder
    jpos_mia[7] = Vec3(-0.20, 1.42, 0.0)   # LeftArm
    jpos_mia[8] = Vec3(-0.48, 1.42, -0.02) # LeftForeArm
    jpos_mia[9] = Vec3(-0.74, 1.42, 0.0)   # LeftHand
    jpos_mia[25] = Vec3(0.08, 1.42, 0.0)   # RightShoulder
    jpos_mia[26] = Vec3(0.20, 1.42, 0.0)   # RightArm
    jpos_mia[27] = Vec3(0.48, 1.42, -0.02) # RightForeArm
    jpos_mia[28] = Vec3(0.74, 1.42, 0.0)   # RightHand
    jpos_mia[44] = Vec3(-0.10, 0.92, 0.0)  # LeftUpLeg
    jpos_mia[45] = Vec3(-0.10, 0.50, 0.02) # LeftLeg
    jpos_mia[46] = Vec3(-0.10, 0.08, 0.0)  # LeftFoot
    jpos_mia[47] = Vec3(-0.10, 0.02, 0.12) # LeftToeBase
    jpos_mia[48] = Vec3(0.10, 0.92, 0.0)   # RightUpLeg
    jpos_mia[49] = Vec3(0.10, 0.50, 0.02)  # RightLeg
    jpos_mia[50] = Vec3(0.10, 0.08, 0.0)   # RightFoot
    jpos_mia[51] = Vec3(0.10, 0.02, 0.12)  # RightToeBase
    mia_add_skeleton(mia_mdl, jpos_mia)

    # Stamp a distinctive custom authored IBM on Hips (joint 0) to prove MIA extraction preserves IBMs
    mia_mdl.skins[0].inverse_bind[0 * 16 + 12] = Float32(-0.1234)
    mia_mdl.skins[0].inverse_bind[0 * 16 + 13] = Float32(-0.9876)
    mia_mdl.skins[0].inverse_bind[0 * 16 + 14] = Float32(-0.4321)

    # Also attach a 3-bone Reeb tail branch to Hips (node 1) in a second skin to verify hybrid MIA + Reeb IK preservation
    var base_t = len(mia_mdl.nodes)
    var t0 = NativeNode(); t0.name = "reeb_branch_tail_0"; t0.translation = Vec3(0.0, 0.0, -0.15); t0.base_translation = t0.translation
    var t1 = NativeNode(); t1.name = "reeb_branch_tail_1"; t1.translation = Vec3(0.0, 0.02, -0.28); t1.base_translation = t1.translation
    var t2 = NativeNode(); t2.name = "reeb_branch_tail_2"; t2.translation = Vec3(0.0, 0.02, -0.28); t2.base_translation = t2.translation
    mia_mdl.nodes.append(t0^)
    mia_mdl.nodes.append(t1^)
    mia_mdl.nodes.append(t2^)
    mia_mdl.nodes[1].children.append(base_t)       # parent under mixamorig:Hips (node 1)
    mia_mdl.nodes[base_t].children.append(base_t + 1)
    mia_mdl.nodes[base_t + 1].children.append(base_t + 2)
    var sk_tail = NativeSkin()
    sk_tail.name = "mia_reeb_tail"
    sk_tail.joints = [1, base_t, base_t + 1, base_t + 2]
    for k in range(4):
        var ib = Mat4()
        ib.values[14] = Float32(0.15 * Float32(k + 1))
        for c in range(16):
            sk_tail.inverse_bind.append(ib.values[c])
    mia_mdl.skins.append(sk_tail^)

    var mia_bones = List[RigBoneSegment]()
    var mia_rig = FrigRigDef()
    var mia_rp = RigPipeResult()
    assert_true(extract_rig_pipe_from_native_model(mia_mdl, "mia", mia_bones, mia_rig, mia_rp))
    assert_equal(len(mia_rig.joints), MIA_JOINTS + 3, "#052: MIA + Reeb tail must merge to 55 unique joints")
    assert_true(
        abs(mia_rig.joints[0].inverse_bind.values[12] - Float32(-0.1234)) < Float32(1.0e-4)
        and abs(mia_rig.joints[0].inverse_bind.values[13] - Float32(-0.9876)) < Float32(1.0e-4),
        "#052: deduplicated MIA extraction must preserve authored inverse_bind matrices",
    )
    var has_reeb_tail_ik = False
    var has_hum_leg_ik = False
    for ci in range(len(mia_rig.ik_chains)):
        ref ch = mia_rig.ik_chains[ci]
        if ch.name == "reeb_branch_tail_0_ik" and ch.role == FRIG_IK_ROLE_TAIL:
            has_reeb_tail_ik = True
        if ch.role == FRIG_IK_ROLE_LEG:
            has_hum_leg_ik = True
    assert_true(has_reeb_tail_ik, "#052: MIA extraction must preserve Reeb-graph IK chains")
    assert_true(has_hum_leg_ik, "#052: MIA extraction must also emit humanoid leg IK chains")


# ---------------------------------------------------------------------------
# 24. v21-D #046/#047/#049/#052: Parallel CPU Skinning, Sub-SM Exit Times &
#     Post-State Names, Rotated pole_local in SDLS/Full-Body, Parallel WindingBvh
#     & Reused JobPool in eval_rig_pipe_with_mesh
# ---------------------------------------------------------------------------


def test_v21d_parallel_skinning_sub_sm_rotated_pole_and_winding_bvh() raises:
    print("  [24/24] v21-D #046/#047/#049/#052 parallel CPU skinning, sub-SM exit times/clocks/names, rotated SDLS pole & parallel WindingBvh...")

    var pool = JobPool()
    assert_true(pool.start(4), "v21-D: JobPool must start 4 workers")
    var pool_ptr = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=pool)))

    # (a) #046: Parallel `skin_mesh_to_buffers_exact` bit-identical vs serial on 1024-vertex 8-inf morphed mesh
    var vc = 1024
    var mesh = NativeMesh()
    mesh.morph_count = 1
    for vi in range(vc):
        var fi = Float32(vi) / Float32(vc)
        var ang = fi * Float32(6.2831853)
        mesh.positions.append(Float32(0.4) * (fi - Float32(0.5)))
        mesh.positions.append(Float32(0.2) + fi * Float32(1.4))
        mesh.positions.append(Float32(0.15) * (Float32(vi % 7) - Float32(3.0)) * Float32(0.1))
        mesh.normals.append(Float32(0.0))
        mesh.normals.append(Float32(0.6))
        mesh.normals.append(Float32(0.8))
        mesh.tangents.append(Float32(1.0))
        mesh.tangents.append(Float32(0.0))
        mesh.tangents.append(Float32(0.0))
        mesh.tangents.append(Float32(1.0) if (vi & 1) == 0 else Float32(-1.0))
        mesh.centers.append(Float32(0.2) * (fi - Float32(0.5)))
        mesh.centers.append(Float32(0.2) + fi * Float32(1.4))
        mesh.centers.append(Float32(0.0))
        mesh.morph_positions.append(Float32(0.03) * (Float32(vi % 5) - Float32(2.0)))
        mesh.morph_positions.append(Float32(0.02))
        mesh.morph_positions.append(Float32(-0.01))
        mesh.morph_normals.append(Float32(0.05))
        mesh.morph_normals.append(Float32(0.0))
        mesh.morph_normals.append(Float32(-0.02))
        mesh.morph_tangents.append(Float32(0.0))
        mesh.morph_tangents.append(Float32(0.04))
        mesh.morph_tangents.append(Float32(0.01))
        # 8 bone influences per vertex
        for k in range(4):
            mesh.joints.append(UInt16((vi + k) % 8))
            mesh.weights.append(Float32(0.18 - Float32(k) * 0.02))
            mesh.joints_extra.append(UInt16((vi + 4 + k) % 8))
            mesh.weights_extra.append(Float32(0.10 - Float32(k) * 0.01))
        _ = ang

    var skin = NativeSkin()
    var mats = List[Mat4]()
    for j in range(8):
        skin.joints.append(j)
        var ib = Mat4()
        ib.values[13] = Float32(-0.12 * Float32(j))
        for c in range(16):
            skin.inverse_bind.append(ib.values[c])
        var qj = Quat.from_axis_angle(
            Vec3(Float32(1.0) if (j & 1) == 0 else Float32(0.0), Float32(1.0), Float32(0.25)).normalized(),
            Float32(0.22) * Float32(j + 1),
        )
        var tj = Vec3(Float32(0.05) * Float32(j), Float32(0.12) * Float32(j), Float32(-0.03) * Float32(j))
        mats.append(trs(tj, qj, Vec3(1.0, 1.0, 1.0)))

    var mw: List[Float32] = [Float32(0.75)]
    var methods: List[Int] = [SKIN_LBS, SKIN_DQS, SKIN_COR]
    for mi in range(len(methods)):
        var meth = methods[mi]
        var op_s = List[Float32](length=vc * 3, fill=Float32(0.0))
        var on_s = List[Float32](length=vc * 3, fill=Float32(0.0))
        var ot_s = List[Float32](length=vc * 4, fill=Float32(0.0))
        var op_p = List[Float32](length=vc * 3, fill=Float32(0.0))
        var on_p = List[Float32](length=vc * 3, fill=Float32(0.0))
        var ot_p = List[Float32](length=vc * 4, fill=Float32(0.0))
        var op_w = List[Float32](length=vc * 3, fill=Float32(0.0))
        var on_w = List[Float32](length=vc * 3, fill=Float32(0.0))
        var ot_w = List[Float32](length=vc * 4, fill=Float32(0.0))

        skin_mesh_to_buffers_exact(mesh, skin, mats, None, meth, mw, op_s, on_s, ot_s)
        skin_mesh_to_buffers_exact(mesh, skin, mats, None, meth, mw, op_p, on_p, ot_p, pool_opt=pool_ptr)
        skin_mesh_to_buffers_exact_parallel(pool, mesh, skin, mats, None, meth, mw, op_w, on_w, ot_w)

        var moved_any = False
        for i in range(vc * 3):
            assert_true(op_p[i] == op_s[i], "#046: parallel skin_mesh_to_buffers_exact positions must be bit-identical vs serial")
            assert_true(on_p[i] == on_s[i], "#046: parallel skin_mesh_to_buffers_exact normals must be bit-identical vs serial")
            assert_true(op_w[i] == op_s[i], "#046: skin_mesh_to_buffers_exact_parallel positions must be bit-identical vs serial")
            assert_true(on_w[i] == on_s[i], "#046: skin_mesh_to_buffers_exact_parallel normals must be bit-identical vs serial")
            if abs(op_s[i] - mesh.positions[i]) > Float32(0.05):
                moved_any = True
        for i in range(vc * 4):
            assert_true(ot_p[i] == ot_s[i], "#046: parallel skin_mesh_to_buffers_exact tangents must be bit-identical vs serial")
            assert_true(ot_w[i] == ot_s[i], "#046: skin_mesh_to_buffers_exact_parallel tangents must be bit-identical vs serial")
        assert_true(moved_any, "#046: skinned mesh must actually deform")

    # (b) #047: BLEND_NODE_STATE_MACHINE 1D/2D/blend_node exit_time transitions,
    #     preserved outgoing sub-SM phase, isolated CrossfadeSlot rates & name-resolved post-states
    var sm_mdl = NativeModel()
    var r_nd = NativeNode(); r_nd.name = "Root"; r_nd.children.append(1)
    var s_nd = NativeNode(); s_nd.name = "spine"; s_nd.translation = Vec3(0.0, 1.0, 0.0)
    sm_mdl.nodes.append(r_nd^); sm_mdl.nodes.append(s_nd^)
    sm_mdl.animations.append(_make_rot_clip("walk_a", 1, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.25)), Float32(1.0)))
    sm_mdl.animations.append(_make_rot_clip("run_b", 1, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(0.65)), Float32(2.0)))
    sm_mdl.animations.append(_make_rot_clip("land_c", 1, Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.95)), Float32(0.0)))

    var clips_sm = List[ClipInfo]()
    clips_sm.append(ClipInfo("walk_a", Float32(1.0), True, Float32(1.0)))
    clips_sm.append(ClipInfo("run_b", Float32(1.0), True, Float32(1.0)))
    clips_sm.append(ClipInfo("land_c", Float32(1.0), True, Float32(1.0)))

    var g47 = AnimGraphDef()
    g47.params.append("speed")     # 0
    g47.params.append("strafe")    # 1
    g47.params.append("trigger")   # 2
    g47.params.append("top_swap")  # 3

    var bs1 = BlendSpaceDef()
    bs1.name = "bs1_loco"
    bs1.param = 0
    bs1.samples.append(BlendSampleDef(0, Float32(0.0)))
    bs1.samples.append(BlendSampleDef(1, Float32(1.0)))
    g47.blend_spaces.append(bs1^)

    var bs2 = BlendSpace2DDef()
    bs2.name = "bs2_loco"
    bs2.param_x = 0
    bs2.param_y = 1
    bs2.samples.append(BlendSample2DDef(0, Float32(0.0), Float32(0.0)))
    bs2.samples.append(BlendSample2DDef(1, Float32(1.0), Float32(0.0)))
    bs2.samples.append(BlendSample2DDef(0, Float32(0.0), Float32(1.0)))
    g47.blend_spaces_2d.append(bs2^)

    var bn_1d = g47.add_blend_node(BlendNodeDef.blend1d_node(0, "bn_1d_leaf"))
    var bn_sm = g47.add_blend_node(BlendNodeDef.state_machine_node(2, 3, "bn_loco_sm"))
    var bn_fast = g47.add_blend_node(BlendNodeDef.clip_node(2, rate=Float32(1.0), loop=True, name="bn_fast_clip"))

    # State 0: top-level SM host (rate=1.0)
    var st_root = StateDef()
    st_root.name = "LocoRoot"
    st_root.clip = -1
    st_root.blend_node = bn_sm
    st_root.rate = Float32(1.0)
    # State 1: top-level fast state (rate=2.5) to test CrossfadeSlot isolated outgoing rate
    var st_fast = StateDef()
    st_fast.name = "FastOverride"
    st_fast.clip = -1
    st_fast.blend_node = bn_fast
    st_fast.rate = Float32(2.5)
    # Sub-SM states [2, 5): 2=SubBlend1D (direct 1D blend space), 3=SubBlend2D (direct 2D), 4=SubPostLand (clip)
    var st_s1 = StateDef()
    st_s1.name = "SubBlend1D"
    st_s1.clip = -1
    st_s1.blend = 0
    var st_s2 = StateDef()
    st_s2.name = "SubBlend2D"
    st_s2.clip = -1
    st_s2.blend_2d = 0
    var st_s3 = StateDef()
    st_s3.name = "SubPostLand"
    st_s3.clip = 2

    g47.states.append(st_root^)
    g47.states.append(st_fast^)
    g47.states.append(st_s1^)
    g47.states.append(st_s2^)
    g47.states.append(st_s3^)

    # Directed transitions with has_exit_time inside sub-SM: SubBlend1D -> SubBlend2D (exit_time=0.55) -> SubPostLand (exit_time=0.50)
    _ = g47.add_directed_transition(
        2, 3, Float32(0.08), [Condition(2, OP_GT, Float32(0.5))], True, Float32(0.55), True, 1,
        duration=Float32(0.25), blend_mode=TRANS_BLEND_CROSSFADE,
    )
    _ = g47.add_directed_transition(
        3, 4, Float32(0.08), [Condition(2, OP_GT, Float32(0.5))], True, Float32(0.50), True, 1,
        duration=Float32(0.25), blend_mode=TRANS_BLEND_CROSSFADE,
    )
    # Top-level crossfade transition LocoRoot -> FastOverride
    _ = g47.add_directed_transition(
        0, 1, Float32(0.08), [Condition(3, OP_GT, Float32(0.5))], False, Float32(0.0), True, 2,
        duration=Float32(0.40), blend_mode=TRANS_BLEND_CROSSFADE,
    )

    var anim47 = Animator()
    anim47.configure(g47, clips_sm)
    anim47.set(0, Float32(0.5))  # speed
    anim47.set(1, Float32(0.2))  # strafe
    anim47.set(2, Float32(1.0))  # trigger armed from start; must WAIT for exit_time!

    # Advance 0.30s (below exit_time=0.55): must remain in SubBlend1D
    for _ in range(4):
        anim47.update(sm_mdl, 47, Float32(0.10))
    assert_equal(
        anim47.resolve_post_state_name("bn_loco_sm"),
        "SubBlend1D",
        "#047: 1D blend-space sub-state must NOT fire exit_time=0.55 before progress reaches 0.55",
    )
    assert_true(anim47.is_in_state("SubBlend1D"))

    # Advance to 0.70s (>= 0.55): must fire SubBlend1D -> SubBlend2D and preserve outgoing phase > 0.5!
    for _ in range(4):
        anim47.update(sm_mdl, 47, Float32(0.10))
    assert_equal(
        anim47.sub_sm_state_name_by_node("bn_loco_sm"),
        "SubBlend2D",
        "#047: 1D blend-space sub-state must fire has_exit_time transition into SubBlend2D",
    )
    assert_equal(anim47.active_leaf_state_name(), "SubBlend2D")
    assert_true(
        anim47.sub_sm_prev_states[bn_sm] == anim47.state_index("SubBlend1D"),
        "#047: outgoing sub-SM state must remain active during 0.25s crossfade",
    )
    assert_true(
        anim47.sub_sm_prev_state_phases[bn_sm] > Float32(0.50),
        "#047: outgoing 1D blend-space sub-SM phase must be preserved during crossfade (got "
        + String(anim47.sub_sm_prev_state_phases[bn_sm])
        + ")",
    )

    # Advance another 0.70s so 2D blend-space sub-state crosses exit_time=0.50 into SubPostLand!
    for _ in range(7):
        anim47.update(sm_mdl, 47, Float32(0.10))
    assert_equal(
        anim47.resolve_post_state_name(),
        "SubPostLand",
        "#047: 2D blend-space sub-state must fire has_exit_time transition into SubPostLand",
    )
    assert_true(anim47.is_in_state("SubPostLand"))
    assert_true(
        anim47.sub_sm_prev_state_phases[bn_sm] > Float32(0.45),
        "#047: outgoing 2D blend-space sub-SM phase must be preserved during crossfade",
    )

    # Trigger top-level crossfade LocoRoot (rate=1.0) -> FastOverride (rate=2.5) and verify slot clock runs at rate=1.0!
    var pre_cf_sm_time = anim47.node_times[bn_sm]
    anim47.set(3, Float32(1.0))
    anim47.update(sm_mdl, 47, Float32(0.10))
    assert_equal(anim47.state_name(), "FastOverride")
    assert_equal(anim47.crossfade.active_count(), 1)
    assert_true(anim47.crossfade.slots[0].has_node_state)
    var slot_dt = anim47.crossfade.slots[0].node_times[bn_sm] - pre_cf_sm_time
    assert_true(
        abs(slot_dt - Float32(0.10)) < Float32(0.015),
        "#047: CrossfadeSlot per-node clock must advance at outgoing state rate=1.0 (not incoming 2.5), got dt="
        + String(slot_dt),
    )

    # Also verify `blend_node` sub-state (`BLEND_NODE_1D`) fires `has_exit_time` + `set_manual_state_by_name`
    var g47b = AnimGraphDef()
    g47b.params.append("speed")
    var bs1b = BlendSpaceDef(); bs1b.name = "bs1b"; bs1b.param = 0
    bs1b.samples.append(BlendSampleDef(0, Float32(0.0)))
    bs1b.samples.append(BlendSampleDef(1, Float32(1.0)))
    g47b.blend_spaces.append(bs1b^)
    var bn1_leaf = g47b.add_blend_node(BlendNodeDef.blend1d_node(0, "bn1_leaf"))
    var bn_sm_b = g47b.add_blend_node(BlendNodeDef.state_machine_node(1, 2, "bn_sm_b"))
    var r_b = StateDef(); r_b.name = "RootB"; r_b.clip = -1; r_b.blend_node = bn_sm_b
    var sb_a = StateDef(); sb_a.name = "SubBn1D"; sb_a.clip = -1; sb_a.blend_node = bn1_leaf
    var sb_b = StateDef(); sb_b.name = "SubAfterBn"; sb_b.clip = 2
    g47b.states.append(r_b^); g47b.states.append(sb_a^); g47b.states.append(sb_b^)
    _ = g47b.add_directed_transition(
        1, 2, Float32(0.08), List[Condition](), True, Float32(0.50), True, 1,
        duration=Float32(0.30), blend_mode=TRANS_BLEND_CROSSFADE,
    )
    var anim47b = Animator()
    anim47b.configure(g47b, clips_sm)
    for _ in range(8):
        anim47b.update(sm_mdl, 48, Float32(0.10))
    assert_equal(
        anim47b.resolve_post_state_name("bn_sm_b"),
        "SubAfterBn",
        "#047: blend_node sub-state must fire has_exit_time transition into SubAfterBn",
    )
    assert_true(
        anim47b.sub_sm_prev_state_phases[bn_sm_b] > Float32(0.45),
        "#047: outgoing blend_node sub-SM phase must be captured from child node_phases",
    )
    assert_true(anim47b.set_manual_state_by_name("SubAfterBn"))
    assert_equal(anim47b.state_name(), "SubAfterBn")
    _ = bn_1d

    # (c) #049: Rotated character root (90 deg & 180 deg yaw) in `solve_chain` FRIG_IK_SDLS & FRIG_IK_FULL_BODY
    var ik_mdl = NativeModel()
    var n_pelvis = NativeNode(); n_pelvis.name = "pelvis"; n_pelvis.translation = Vec3(0.0, 1.0, 0.0); n_pelvis.base_translation = n_pelvis.translation; n_pelvis.children.append(1)
    var n_hip = NativeNode(); n_hip.name = "hip"; n_hip.translation = Vec3(0.0, 0.0, 0.0); n_hip.base_translation = n_hip.translation; n_hip.children.append(2)
    var n_knee = NativeNode(); n_knee.name = "knee"; n_knee.translation = Vec3(0.0, -0.45, 0.0); n_knee.base_translation = n_knee.translation; n_knee.children.append(3)
    var n_foot = NativeNode(); n_foot.name = "foot"; n_foot.translation = Vec3(0.0, -0.45, 0.0); n_foot.base_translation = n_foot.translation
    ik_mdl.nodes.append(n_pelvis^)
    ik_mdl.nodes.append(n_hip^)
    ik_mdl.nodes.append(n_knee^)
    ik_mdl.nodes.append(n_foot^)
    ik_mdl.roots.append(0)

    var solver49 = FullBodyIkSolver(pelvis_node=-1)
    solver49.pelvis_pull_gain = Float32(0.0)
    solver49.add_chain(FullBodyIkChain("leg_sdls", 1, 2, 3, Vec3(0.0, 0.0, 1.0), FRIG_IK_SDLS, FRIG_IK_ROLE_LEG))
    solver49.add_chain(FullBodyIkChain("leg_fb", 1, 2, 3, Vec3(0.0, 0.0, 1.0), FRIG_IK_FULL_BODY, FRIG_IK_ROLE_LEG))

    var yaws: List[Float32] = [Float32(0.5) * _PI, _PI]  # 90 deg (+Z -> +X) and 180 deg (+Z -> -Z)
    for yi in range(len(yaws)):
        var q_yaw = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), yaws[yi])
        var expected_pole = q_yaw.rotate(Vec3(0.0, 0.0, 1.0)).normalized()
        for ci in range(2):
            var sk49 = SkeletonInstance()
            sk49.reset_to_rest(ik_mdl)
            sk49.pose.r[0] = q_yaw
            sk49.update_matrices(ik_mdl)
            var p_root = sk49.global_position(1)
            # Reachable bent-leg target directly below hip (0.65m vs 0.90m full length)
            var foot_tgt = p_root + Vec3(0.0, -0.65, 0.0)
            var ik_res = solver49.solve_chain(sk49, ik_mdl, ci, foot_tgt, max_iters=40, tol=Float32(1.0e-3))
            assert_true(
                ik_res.max_pos_err_m < Float32(0.03),
                "#049: rotated SDLS/FullBody solve_chain must converge (err=" + String(ik_res.max_pos_err_m) + ")",
            )
            var knee_off = sk49.global_position(2) - p_root
            var pole_dot = knee_off.dot(expected_pole)
            assert_true(
                pole_dot > Float32(0.08),
                "#049: rotated pelvis yaw=" + String(yaws[yi])
                + " chain=" + String(ci)
                + " must bend knee along rotated pole_local (dot=" + String(pole_dot) + ")",
            )

    # (d) #052: Parallel open-mesh `WindingBvh.eval_winding` & `fit_skeleton_to_mesh_interior` bit-identical
    #     parity + `eval_rig_pipe_with_mesh` reusing caller `JobPool`
    var lvl52 = BrushLevel()
    _ = lvl52.add_box(Vec3(-0.30, 0.0, -0.25), Vec3(0.30, 1.20, 0.25))
    var closed_box = lvl52.build_mesh()
    # Remove one side face (+X) so X-axis scanlines have `net_w != 0` and exercise WindingBvh interior fill
    var open_mesh = closed_box.copy()
    open_mesh.indices.clear()
    for t in range(0, len(closed_box.indices) - 2, 3):
        var i0 = closed_box.indices[t]
        var i1 = closed_box.indices[t + 1]
        var i2 = closed_box.indices[t + 2]
        var x0 = closed_box.positions[i0 * 3]
        var x1 = closed_box.positions[i1 * 3]
        var x2 = closed_box.positions[i2 * 3]
        if x0 > Float32(0.28) and x1 > Float32(0.28) and x2 > Float32(0.28):
            continue
        open_mesh.indices.append(i0)
        open_mesh.indices.append(i1)
        open_mesh.indices.append(i2)

    var bones52 = List[RigBoneSegment]()
    bones52.append(RigBoneSegment("pelvis", -1, Vec3(0.0, 0.15, 0.0), Vec3(0.0, 0.55, 0.0), Float32(0.10)))
    bones52.append(RigBoneSegment("spine", 0, Vec3(0.0, 0.55, 0.0), Vec3(0.0, 0.95, 0.0), Float32(0.10)))
    bones52.append(RigBoneSegment("head", 1, Vec3(0.0, 0.95, 0.0), Vec3(0.0, 1.12, 0.0), Float32(0.08)))

    var geo_ser = bind_mesh_geodesic_voxel(open_mesh, bones52, grid_resolution=18, falloff_power=Float32(3.5))
    var geo_par = bind_mesh_geodesic_voxel_parallel(pool, open_mesh, bones52, grid_resolution=18, falloff_power=Float32(3.5))
    assert_true(geo_ser.winding_fallback_rows > 0, "#052: open mesh must exercise WindingBvh fallback rows")
    assert_equal(geo_par.winding_fallback_rows, geo_ser.winding_fallback_rows)
    assert_true(geo_par.used_parallel_winding, "#052: parallel open-mesh bind must dispatch WindingBvh rows on JobPool")
    assert_true(geo_par.used_parallel_dijkstra, "#052: parallel bind must dispatch Dijkstra on JobPool")
    assert_equal(geo_par.occupied_voxels, geo_ser.occupied_voxels, "#052: parallel open-mesh voxel count must match serial")
    assert_equal(len(geo_par.vert_dists), len(geo_ser.vert_dists))
    for i in range(len(geo_ser.vert_dists)):
        assert_true(geo_par.vert_dists[i] == geo_ser.vert_dists[i], "#052: parallel open-mesh vert_dists must be bit-identical vs serial")
    for i in range(len(geo_ser.mesh.weights)):
        assert_true(geo_par.mesh.weights[i] == geo_ser.mesh.weights[i], "#052: parallel open-mesh weights must be bit-identical vs serial")
        assert_equal(Int(geo_par.mesh.joints[i]), Int(geo_ser.mesh.joints[i]))

    # Parallel `fit_skeleton_to_mesh_interior` bit-identical parity
    var fit_ser = List[RigBoneSegment]()
    fit_ser.append(RigBoneSegment("b0", -1, Vec3(0.42, 0.25, 0.0), Vec3(0.05, 0.65, 0.0), Float32(0.10)))
    fit_ser.append(RigBoneSegment("b1", 0, Vec3(0.05, 0.65, 0.0), Vec3(-0.38, 1.05, 0.0), Float32(0.10)))
    var fit_par = List[RigBoneSegment]()
    fit_par.append(RigBoneSegment("b0", -1, Vec3(0.42, 0.25, 0.0), Vec3(0.05, 0.65, 0.0), Float32(0.10)))
    fit_par.append(RigBoneSegment("b1", 0, Vec3(0.05, 0.65, 0.0), Vec3(-0.38, 1.05, 0.0), Float32(0.10)))
    var n_fit_s = fit_skeleton_to_mesh_interior(closed_box, fit_ser)
    var n_fit_p = fit_skeleton_to_mesh_interior(closed_box, fit_par, pool_opt=pool_ptr)
    assert_equal(n_fit_p, n_fit_s, "#052: parallel fit_skeleton_to_mesh_interior refined count must match serial")
    assert_true(n_fit_s > 0)
    for bi in range(len(fit_ser)):
        assert_true(
            fit_par[bi].head.x == fit_ser[bi].head.x
            and fit_par[bi].head.y == fit_ser[bi].head.y
            and fit_par[bi].head.z == fit_ser[bi].head.z,
            "#052: parallel fitted head must be bit-identical vs serial",
        )
        assert_true(
            fit_par[bi].tail.x == fit_ser[bi].tail.x
            and fit_par[bi].tail.y == fit_ser[bi].tail.y
            and fit_par[bi].tail.z == fit_ser[bi].tail.z,
            "#052: parallel fitted tail must be bit-identical vs serial",
        )

    # `eval_rig_pipe_with_mesh` + `autorig_mesh_to_flrig` + `bind_mesh_to_flrig` reusing caller `JobPool`
    var rp_auto = eval_rig_pipe_with_mesh("autorig humanoid 16", closed_box, pool_opt=pool_ptr)
    assert_true(rp_auto.ok and rp_auto.has_bound_mesh and rp_auto.has_flrig)
    assert_true(rp_auto.reused_external_pool, "#052: eval_rig_pipe_with_mesh must reuse caller JobPool")
    assert_true(rp_auto.used_parallel_dijkstra)
    assert_true(pool.ready(), "#052: eval_rig_pipe_with_mesh must NOT stop caller's JobPool")

    var rp_bind = bind_mesh_to_flrig(closed_box, "humanoid", 16, pool_opt=pool_ptr)
    assert_true(rp_bind.ok and rp_bind.has_bound_mesh and rp_bind.reused_external_pool)
    assert_true(pool.ready(), "#052: bind_mesh_to_flrig must leave caller's JobPool alive")

    var rp_helper = autorig_mesh_to_flrig(closed_box, "humanoid", 16, pool_opt=pool_ptr)
    assert_true(rp_helper.ok and rp_helper.has_bound_mesh and rp_helper.reused_external_pool)
    assert_true(pool.ready(), "#052: autorig_mesh_to_flrig must leave caller's JobPool alive")

    pool.stop()


# ---------------------------------------------------------------------------
# 25. v22-C #047 Named Sub-SM/BlendNode JSON, #050 SpringBones Tree Auto-Bind
#     & Fresh Parent Matrices, #052 HJNT Calibration & Spatial-Grid Geodesic
# ---------------------------------------------------------------------------


def _make_v22c_humanoid_ur_skeleton() -> UrSkeleton:
    # Full 15-bone humanoid in Y-up converted to UniRig Z-up via (x, -z, y)
    var names: List[String] = [
        "hips", "spine", "chest", "neck", "head",
        "left_upper_leg", "left_lower_leg", "left_foot",
        "right_upper_leg", "right_lower_leg", "right_foot",
        "left_upper_arm", "left_lower_arm", "left_hand",
        "right_upper_arm", "right_lower_arm", "right_hand",
    ]
    var pars: List[Int] = [
        -1, 0, 1, 2, 3,
        0, 5, 6,
        0, 8, 9,
        2, 11, 12,
        2, 14, 15,
    ]
    var heads_y: List[Vec3] = [
        Vec3(0.0, 0.95, 0.0), Vec3(0.0, 1.12, 0.0), Vec3(0.0, 1.32, 0.0),
        Vec3(0.0, 1.50, 0.0), Vec3(0.0, 1.62, 0.0),
        Vec3(0.11, 0.90, 0.0), Vec3(0.11, 0.48, 0.0), Vec3(0.11, 0.05, 0.0),
        Vec3(-0.11, 0.90, 0.0), Vec3(-0.11, 0.48, 0.0), Vec3(-0.11, 0.05, 0.0),
        Vec3(0.18, 1.40, 0.0), Vec3(0.46, 1.40, 0.0), Vec3(0.74, 1.40, 0.0),
        Vec3(-0.18, 1.40, 0.0), Vec3(-0.46, 1.40, 0.0), Vec3(-0.74, 1.40, 0.0),
    ]
    var tails_y: List[Vec3] = [
        Vec3(0.0, 1.12, 0.0), Vec3(0.0, 1.32, 0.0), Vec3(0.0, 1.50, 0.0),
        Vec3(0.0, 1.62, 0.0), Vec3(0.0, 1.78, 0.0),
        Vec3(0.11, 0.48, 0.0), Vec3(0.11, 0.05, 0.0), Vec3(0.11, 0.02, 0.14),
        Vec3(-0.11, 0.48, 0.0), Vec3(-0.11, 0.05, 0.0), Vec3(-0.11, 0.02, 0.14),
        Vec3(0.46, 1.40, 0.0), Vec3(0.74, 1.40, 0.0), Vec3(0.86, 1.40, 0.0),
        Vec3(-0.46, 1.40, 0.0), Vec3(-0.74, 1.40, 0.0), Vec3(-0.86, 1.40, 0.0),
    ]
    var sk = UrSkeleton()
    for i in range(len(names)):
        sk.names.append(names[i])
        sk.parents.append(pars[i])
        # Y-up (x, y, z) -> UniRig Z-up (x, -z, y)
        sk.joints.append(UrVec3(heads_y[i].x, -heads_y[i].z, heads_y[i].y))
        sk.tails.append(UrVec3(tails_y[i].x, -tails_y[i].z, tails_y[i].y))
    return sk^


def _make_dense_grid_prism_mesh(nx: Int, ny: Int, nz: Int) -> NativeMesh:
    """Subdivided closed box (`vc >= 2*(nx*ny + nx*nz + ny*nz)`) to exercise spatial grid & parallel Laplacian."""
    var m = NativeMesh()
    var x0 = Float32(-0.25); var x1 = Float32(0.25)
    var y0 = Float32(0.0); var y1 = Float32(1.20)
    var z0 = Float32(-0.15); var z1 = Float32(0.15)
    # Build 6 subdivided faces and weld shared grid vertices via a 3D index lattice
    var idx_map = List[Int](length=(nx + 1) * (ny + 1) * (nz + 1), fill=-1)
    for iz in range(nz + 1):
        var fz = Float32(iz) / Float32(nz)
        var pz = z0 + (z1 - z0) * fz
        for iy in range(ny + 1):
            var fy = Float32(iy) / Float32(ny)
            var py = y0 + (y1 - y0) * fy
            for ix in range(nx + 1):
                if ix != 0 and ix != nx and iy != 0 and iy != ny and iz != 0 and iz != nz:
                    continue
                var fx = Float32(ix) / Float32(nx)
                var px = x0 + (x1 - x0) * fx
                var vid = len(m.positions) // 3
                idx_map[(iz * (ny + 1) + iy) * (nx + 1) + ix] = vid
                m.positions.append(px)
                m.positions.append(py)
                m.positions.append(pz)

    def _gid(idx_map_ref: List[Int], ix: Int, iy: Int, iz: Int) {imm} -> Int:
        return idx_map_ref[(iz * (ny + 1) + iy) * (nx + 1) + ix]

    # +Z and -Z faces
    for iy in range(ny):
        for ix in range(nx):
            var a = _gid(idx_map, ix, iy, nz); var b = _gid(idx_map, ix + 1, iy, nz)
            var c = _gid(idx_map, ix + 1, iy + 1, nz); var d = _gid(idx_map, ix, iy + 1, nz)
            m.indices.append(a); m.indices.append(b); m.indices.append(c)
            m.indices.append(a); m.indices.append(c); m.indices.append(d)
            var e = _gid(idx_map, ix, iy, 0); var f = _gid(idx_map, ix + 1, iy, 0)
            var g = _gid(idx_map, ix + 1, iy + 1, 0); var h = _gid(idx_map, ix, iy + 1, 0)
            m.indices.append(e); m.indices.append(g); m.indices.append(f)
            m.indices.append(e); m.indices.append(h); m.indices.append(g)
    # +X and -X faces
    for iz in range(nz):
        for iy in range(ny):
            var a = _gid(idx_map, nx, iy, iz); var b = _gid(idx_map, nx, iy + 1, iz)
            var c = _gid(idx_map, nx, iy + 1, iz + 1); var d = _gid(idx_map, nx, iy, iz + 1)
            m.indices.append(a); m.indices.append(b); m.indices.append(c)
            m.indices.append(a); m.indices.append(c); m.indices.append(d)
            var e = _gid(idx_map, 0, iy, iz); var f = _gid(idx_map, 0, iy + 1, iz)
            var g = _gid(idx_map, 0, iy + 1, iz + 1); var h = _gid(idx_map, 0, iy, iz + 1)
            m.indices.append(e); m.indices.append(g); m.indices.append(f)
            m.indices.append(e); m.indices.append(h); m.indices.append(g)
    # +Y and -Y faces
    for iz in range(nz):
        for ix in range(nx):
            var a = _gid(idx_map, ix, ny, iz); var b = _gid(idx_map, ix, ny, iz + 1)
            var c = _gid(idx_map, ix + 1, ny, iz + 1); var d = _gid(idx_map, ix + 1, ny, iz)
            m.indices.append(a); m.indices.append(b); m.indices.append(c)
            m.indices.append(a); m.indices.append(c); m.indices.append(d)
            var e = _gid(idx_map, ix, 0, iz); var f = _gid(idx_map, ix, 0, iz + 1)
            var g = _gid(idx_map, ix + 1, 0, iz + 1); var h = _gid(idx_map, ix + 1, 0, iz)
            m.indices.append(e); m.indices.append(g); m.indices.append(f)
            m.indices.append(e); m.indices.append(h); m.indices.append(g)
    return m^


def _str_to_bytes_v22c(s: String) -> List[UInt8]:
    var raw = s.as_bytes()
    var out = List[UInt8](capacity=len(raw))
    for i in range(len(raw)):
        out.append(raw[i])
    return out^


def test_v22c_named_sub_sm_spring_tree_hjnt_and_spatial_grid() raises:
    print("  [25/25] v22-C #047 named sub-SM/BlendNode JSON, #050 SpringBones tree auto-bind & fresh mats, #052 HJNT + spatial-grid...")

    # =========================================================================
    # 1. #047: JSON parse_anim_graph named sub_states / sub_state_start + named
    #    child_a / child_b (including forward ref) + integer fallback + .flanim v3 roundtrip
    # =========================================================================
    var clips_47: List[String] = ["idle", "walk", "run", "slash"]
    var graph_json = String(
        '{'
        '"name": "v22c_named_graph",'
        '"params": ["speed", "combat_blend", "attack"],'
        '"blend_nodes": ['
        '  {"name": "root_lerp", "kind": "lerp", "child_a": "loco_sm", "child_b": "combat_sm", "weight_param": "combat_blend"},'
        '  {"name": "loco_sm", "kind": "state_machine", "sub_states": ["SubWalk", "SubRun"]},'
        '  {"name": "combat_sm", "kind": "state_machine", "sub_state_start": "CombatIdle", "sub_state_count": 2},'
        '  {"name": "legacy_int_sm", "kind": "state_machine", "sub_state_start": 1, "sub_state_count": 2},'
        '  {"name": "legacy_int_lerp", "kind": "lerp", "child_a": 1, "child_b": 2, "weight": 0.5}'
        '],'
        '"states": ['
        '  {"name": "Main", "blend_node": "root_lerp"},'
        '  {"name": "SubWalk", "clip": "walk"},'
        '  {"name": "SubRun", "clip": "run"},'
        '  {"name": "CombatIdle", "clip": "idle"},'
        '  {"name": "CombatSlash", "clip": "slash"}'
        '],'
        '"transitions": ['
        '  {"from": "SubWalk", "to": "SubRun", "when": [["speed", ">", 0.5]], "blend": 0.08, "directed": true},'
        '  {"from": "CombatIdle", "to": "CombatSlash", "when": [["attack", ">", 0.5]], "blend": 0.05, "directed": true}'
        ']'
        '}'
    )
    var g47 = parse_anim_graph(parse_json(_str_to_bytes_v22c(graph_json)), clips_47)
    assert_equal(len(g47.blend_nodes), 5)
    # Forward-referenced named child_a / child_b on root_lerp
    assert_equal(g47.blend_nodes[0].child_a, 1, "#047: named child_a 'loco_sm' must resolve to index 1")
    assert_equal(g47.blend_nodes[0].child_b, 2, "#047: named child_b 'combat_sm' must resolve to index 2")
    # Named sub_states array on loco_sm -> [1, 2)
    assert_equal(g47.blend_nodes[1].sub_state_start, 1, "#047: sub_states ['SubWalk','SubRun'] start == 1")
    assert_equal(g47.blend_nodes[1].sub_state_count, 2, "#047: sub_states ['SubWalk','SubRun'] count == 2")
    # Named sub_state_start on combat_sm -> [3, 2)
    assert_equal(g47.blend_nodes[2].sub_state_start, 3, "#047: named sub_state_start 'CombatIdle' == 3")
    assert_equal(g47.blend_nodes[2].sub_state_count, 2, "#047: combat_sm sub_state_count == 2")
    # Integer backward compatibility preserved
    assert_equal(g47.blend_nodes[3].sub_state_start, 1)
    assert_equal(g47.blend_nodes[3].sub_state_count, 2)
    assert_equal(g47.blend_nodes[4].child_a, 1)
    assert_equal(g47.blend_nodes[4].child_b, 2)

    # .flanim v3 lossless binary roundtrip & live Animator evaluation
    var flanim_bytes = save_flanim_bytes(g47)
    var g47_rt = load_flanim_bytes(flanim_bytes)
    assert_equal(len(g47_rt.blend_nodes), 5)
    assert_equal(g47_rt.blend_nodes[0].child_a, 1)
    assert_equal(g47_rt.blend_nodes[0].child_b, 2)
    assert_equal(g47_rt.blend_nodes[1].sub_state_start, 1)
    assert_equal(g47_rt.blend_nodes[1].sub_state_count, 2)
    assert_equal(g47_rt.blend_nodes[2].sub_state_start, 3)
    assert_equal(g47_rt.blend_nodes[2].sub_state_count, 2)

    var mdl47 = NativeModel()
    var n47 = NativeNode(); n47.name = "root"; mdl47.nodes.append(n47^); mdl47.roots.append(0)
    for ci in range(4):
        var clip = NativeAnimation(); clip.name = clips_47[ci]; clip.duration = Float32(1.0)
        var ch = NativeChannel(); ch.node = 0; ch.path = 0
        ch.times.append(Float32(0.0)); ch.times.append(Float32(1.0))
        ch.values.append(Float32(ci)); ch.values.append(Float32(0.0)); ch.values.append(Float32(0.0))
        ch.values.append(Float32(ci)); ch.values.append(Float32(0.0)); ch.values.append(Float32(0.0))
        clip.channels.append(ch^)
        mdl47.animations.append(clip^)
    var cinfo47 = List[ClipInfo]()
    for ci in range(4):
        cinfo47.append(ClipInfo(clips_47[ci], Float32(1.0), True, Float32(1.0)))
    var anim47 = Animator()
    anim47.configure(g47_rt, cinfo47)
    anim47.set(0, Float32(0.8))  # speed > 0.5 -> SubRun
    anim47.set(1, Float32(0.5))  # combat_blend = 0.5
    anim47.set(2, Float32(1.0))  # attack > 0.5 -> CombatSlash
    anim47.update(mdl47, 1, Float32(0.05))
    anim47.update(mdl47, 1, Float32(0.05))
    assert_equal(anim47.resolve_post_state_name("loco_sm"), "SubRun", "#047: JSON sub_states SM must transition to SubRun")
    assert_equal(anim47.resolve_post_state_name("combat_sm"), "CombatSlash", "#047: JSON sub_state_start SM must transition to CombatSlash")

    # Error checks: non-contiguous sub_states and unknown child_a must raise cleanly
    var bad_noncontig = String(
        '{"blend_nodes":[{"name":"bad_sm","kind":"state_machine","sub_states":["A","C"]}],'
        '"states":[{"name":"A","clip":"idle"},{"name":"B","clip":"walk"},{"name":"C","clip":"run"}]}'
    )
    var caught_noncontig = False
    try:
        _ = parse_anim_graph(parse_json(_str_to_bytes_v22c(bad_noncontig)), clips_47)
    except:
        caught_noncontig = True
    assert_true(caught_noncontig, "#047: non-contiguous sub_states must raise")

    var bad_child = String(
        '{"blend_nodes":[{"name":"bad_l","kind":"lerp","child_a":"missing_node","child_b":0}],'
        '"states":[{"name":"A","clip":"idle"}]}'
    )
    var caught_bad_child = False
    try:
        _ = parse_anim_graph(parse_json(_str_to_bytes_v22c(bad_child)), clips_47)
    except:
        caught_bad_child = True
    assert_true(caught_bad_child, "#047: unknown named child_a must raise")

    # =========================================================================
    # 2. #050: SecondaryMotionComponent branching SpringBones tree + Manifest
    #    auto-bind + fresh parent world_matrices after animated root rotation
    # =========================================================================
    # Model: 0=root -> 1=cape_root -> 2=cape_left, 3=cape_right (branching tree!)
    var sm_mdl = NativeModel()
    var sm_names: List[String] = ["root", "cape_root", "cape_left", "cape_right"]
    var sm_pos: List[Vec3] = [
        Vec3(0.0, 1.4, 0.0),
        Vec3(0.0, 0.0, -0.15),
        Vec3(-0.12, -0.25, 0.0),
        Vec3(0.12, -0.25, 0.0),
    ]
    for i in range(4):
        var nd = NativeNode()
        nd.name = sm_names[i]
        nd.translation = sm_pos[i]
        nd.base_translation = sm_pos[i]
        sm_mdl.nodes.append(nd^)
    sm_mdl.nodes[0].children.append(1)
    sm_mdl.nodes[1].children.append(2)
    sm_mdl.nodes[1].children.append(3)
    sm_mdl.roots.append(0)

    # Manifest declaring branching spring tree + torso capsule collider
    var sm_mf = AssetManifest()
    var mb_root = ManifestBone("cape_root", "root", Vec3(0.0, 1.4, -0.15))
    mb_root.spring = True
    mb_root.tail = Vec3(0.0, 1.15, -0.15)
    mb_root.stiffness = Float32(10.0); mb_root.drag = Float32(0.10); mb_root.gravity = Float32(9.81); mb_root.wind = Float32(1.0); mb_root.radius = Float32(0.03)
    var mb_l = ManifestBone("cape_left", "cape_root", Vec3(-0.12, 1.15, -0.15))
    mb_l.spring = True
    mb_l.tail = Vec3(-0.12, 0.85, -0.15)
    mb_l.stiffness = Float32(8.0); mb_l.drag = Float32(0.10); mb_l.gravity = Float32(9.81); mb_l.wind = Float32(1.0); mb_l.radius = Float32(0.03)
    var mb_r = ManifestBone("cape_right", "cape_root", Vec3(0.12, 1.15, -0.15))
    mb_r.spring = True
    mb_r.tail = Vec3(0.12, 0.85, -0.15)
    mb_r.stiffness = Float32(8.0); mb_r.drag = Float32(0.10); mb_r.gravity = Float32(9.81); mb_r.wind = Float32(1.0); mb_r.radius = Float32(0.03)
    sm_mf.skeleton.append(mb_root^)
    sm_mf.skeleton.append(mb_l^)
    sm_mf.skeleton.append(mb_r^)
    var col_mat = List[Float32](length=16, fill=Float32(0.0))
    col_mat[0] = Float32(1.0); col_mat[5] = Float32(1.0); col_mat[10] = Float32(1.0); col_mat[15] = Float32(1.0)
    col_mat[13] = Float32(-0.35)
    sm_mf.volumes.append(ManifestVolume("hurt", "root", "capsule", Vec3(0.24, 0.60, 0.24), col_mat^))

    var app50 = EngineApp(AppConfig(headless=True))
    AnimPlugin().build(app50)
    var cache50_ptr = app50.resources.get_ptr_mut[AnimAssetCache]()
    assert_true(Bool(cache50_ptr))
    cache50_ptr.value()[].register_model(UInt64(5001), sm_mdl.copy())
    cache50_ptr.value()[].register_manifest(UInt64(5001), sm_mf^)

    # Spawn entity with ONLY SkeletonComponent + LocalTransform -> manifest auto-bind must attach SecondaryMotionComponent!
    var e_tree = app50.world.spawn()
    _ = app50.world.insert[LocalTransform](e_tree, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    var sk_tree = SkeletonInstance()
    sk_tree.reset_to_rest(sm_mdl)
    _ = app50.world.insert[SkeletonComponent](e_tree, SkeletonComponent(UInt64(5001), sk_tree^))
    app50.step_one_frame(Float32(1.0 / 60.0))

    var sm_auto_p = app50.world.get_ptr_mut[SecondaryMotionComponent](e_tree)
    assert_true(Bool(sm_auto_p), "#050: _sys_anim_secondary_motion must auto-bind ManifestBone.spring onto SkeletonComponent entities")
    assert_equal(sm_auto_p.value()[].spring_tree.count(), 3, "#050: branching tree must bind all 3 spring bones (root + left + right)")
    assert_equal(len(sm_auto_p.value()[].spring_tree.colliders), 1, "#050: ManifestVolume capsule collider must bind automatically")
    assert_equal(sm_auto_p.value()[].spring_tree.bones[1].parent_spring, 0, "#050: left branch must parent to spring bone 0")
    assert_equal(sm_auto_p.value()[].spring_tree.bones[2].parent_spring, 0, "#050: right branch must parent to spring bone 0")

    # Apply wind & rotate animated root bone by 90 deg yaw WITHOUT manual update_matrices -> must update fresh matrices!
    sm_auto_p.value()[].wind = Vec3(18.0, 0.0, 0.0)
    var sk_mut50 = app50.world.get_ptr_mut[SkeletonComponent](e_tree)
    sk_mut50.value()[].skeleton.pose.r[0] = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), _PI * Float32(0.5))
    # Intentionally DO NOT call update_matrices here — _sys_anim_secondary_motion must refresh world_matrices!
    for _ in range(25):
        app50.step_one_frame(Float32(1.0 / 60.0))
    var sk_after50 = app50.world.get_ptr[SkeletonComponent](e_tree)
    # After 90 deg +Y yaw on root, cape_root local (0, 0, -0.15) rotates to (-0.15, 0, 0) in model space!
    var cape_root_pos = sk_after50.value()[].skeleton.global_position(1)
    assert_true(cape_root_pos.x < Float32(-0.10), "#050: SpringBones.update_skeleton must refresh stale world_matrices after animated root rotation")
    var sm_final50 = app50.world.get_ptr[SecondaryMotionComponent](e_tree)
    assert_true(sm_final50.value()[].spring_tree.tails[1].x > Float32(-0.10), "#050: left branch must deflect under +X wind")
    assert_true(sm_final50.value()[].spring_tree.tails[2].x > Float32(-0.10), "#050: right branch must deflect under +X wind")

    # Verify v2 SecondaryMotionComponent binary roundtrip preserves branching SpringBones tree
    var bw50 = BlobWriter()
    sm_final50.value()[].write_bin(bw50)
    var br50 = BlobReader(bw50.data.copy())
    var sm_rt50 = SecondaryMotionComponent.read_bin(br50, SecondaryMotionComponent.SCHEMA_VERSION)
    assert_equal(sm_rt50.spring_tree.count(), 3)
    assert_equal(len(sm_rt50.spring_tree.colliders), 1)
    assert_true(abs(sm_rt50.spring_tree.tails[1].x - sm_final50.value()[].spring_tree.tails[1].x) < Float32(1.0e-5))

    # Also test DirectSpringChain parent-before-child writeback with REVERSED target_bone_nodes [child, parent]
    # and animated root rotation without manual update_matrices!
    var e_chain = app50.world.spawn()
    _ = app50.world.insert[LocalTransform](e_chain, LocalTransform(Vec3(0.0, 0.0, 0.0)))
    var sk_ch = SkeletonInstance()
    sk_ch.reset_to_rest(sm_mdl)
    sk_ch.pose.r[0] = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), _PI * Float32(0.5))
    _ = app50.world.insert[SkeletonComponent](e_chain, SkeletonComponent(UInt64(5001), sk_ch^))
    var ch_offs: List[Vec3] = [Vec3(0.0, -0.25, 0.0), Vec3(0.0, -0.25, 0.0)]
    var dchain = DirectSpringChain(ch_offs, stiffness=Float32(6.0), drag=Float32(0.10), gravity=Float32(-9.81))
    var rev_nodes: List[Int] = [2, 1]  # intentionally child (2) before parent (1)!
    var sm_ch = SecondaryMotionComponent(dchain^, rev_nodes^, Vec3(0.0, 1.4, 0.0), Vec3(22.0, 0.0, 0.0), True, SpringBones(), False)
    _ = app50.world.insert[SecondaryMotionComponent](e_chain, sm_ch^)
    for _ in range(15):
        app50.step_one_frame(Float32(1.0 / 60.0))
    var sk_ch_fin = app50.world.get_ptr[SkeletonComponent](e_chain)
    var sm_ch_fin = app50.world.get_ptr[SecondaryMotionComponent](e_chain)
    # Verify final global_rotation of child bone 2 matches DirectSpringChain.world_link_rot(0) (exact parent-before-child propagation!)
    var got_q2 = sk_ch_fin.value()[].skeleton.global_rotation(2)
    var exp_q2 = sm_ch_fin.value()[].chain.world_link_rot(0)
    var dot_q2 = abs(got_q2.x * exp_q2.x + got_q2.y * exp_q2.y + got_q2.z * exp_q2.z + got_q2.w * exp_q2.w)
    assert_true(dot_q2 > Float32(0.999), "#050: reversed target_bone_nodes must write parent before child with fresh world_matrices")

    # =========================================================================
    # 3. #052: Auto-Rig Anatomical HJNT Hinge Calibration + Tighter Spine/Neck
    #    Cones across _compile_flrig_from_state, ur_skeleton_to_flrig, and
    #    extract_rig_pipe_from_native_model + Spatial-Grid & Parallel Laplacian
    # =========================================================================
    # (a) ur_skeleton_to_flrig on full humanoid UrSkeleton
    var ur_sk = _make_v22c_humanoid_ur_skeleton()
    var ur_rig = ur_skeleton_to_flrig(ur_sk, "v22c_ur_hero")
    var l_knee_i = -1; var r_knee_i = -1; var l_elbow_i = -1; var r_elbow_i = -1
    var spine_i = -1; var chest_i = -1; var neck_i = -1
    for ji in range(len(ur_rig.joints)):
        var jn = ur_rig.joints[ji].name
        if jn == "left_lower_leg": l_knee_i = ji
        elif jn == "right_lower_leg": r_knee_i = ji
        elif jn == "left_lower_arm": l_elbow_i = ji
        elif jn == "right_lower_arm": r_elbow_i = ji
        elif jn == "spine": spine_i = ji
        elif jn == "chest": chest_i = ji
        elif jn == "neck": neck_i = ji
    assert_true(l_knee_i >= 0 and r_knee_i >= 0 and l_elbow_i >= 0 and r_elbow_i >= 0)
    assert_true(ur_rig.joints[l_knee_i].is_hinge and ur_rig.joints[r_knee_i].is_hinge, "#052: ur_skeleton_to_flrig must emit HJNT hinge on knees")
    assert_true(ur_rig.joints[l_elbow_i].is_hinge and ur_rig.joints[r_elbow_i].is_hinge, "#052: ur_skeleton_to_flrig must emit HJNT hinge on elbows")
    assert_true(not ur_rig.joints[l_knee_i].hinge_allow_twist and ur_rig.joints[l_knee_i].hinge_min_rad >= Float32(-0.01))
    assert_true(ur_rig.joints[l_knee_i].hinge_max_rad > Float32(2.3))
    # Knee bend axis for leg down -Y with +Z pole must be +X so +theta flexes shin backward (-Z)
    assert_true(ur_rig.joints[l_knee_i].hinge_axis.x > Float32(0.95), "#052: straight leg +Z pole hinge axis must be +X")
    # Spine/chest/neck must have tighter anatomical cones than generic 1.35 rad
    assert_true(ur_rig.joints[spine_i].has_dof_limits and not ur_rig.joints[spine_i].is_hinge and ur_rig.joints[spine_i].swing_x_rad < Float32(0.60))
    assert_true(ur_rig.joints[chest_i].has_dof_limits and not ur_rig.joints[chest_i].is_hinge and ur_rig.joints[chest_i].swing_x_rad < Float32(0.50))
    assert_true(ur_rig.joints[neck_i].has_dof_limits and not ur_rig.joints[neck_i].is_hinge and ur_rig.joints[neck_i].swing_x_rad < Float32(0.65))

    # .flrig v2 roundtrip preserves HJNT and FullBodyIkSolver prevents knee hyperextension & twist!
    var ur_flrig_bytes = save_flrig_bytes(ur_rig)
    var ur_rig_rt = load_flrig_bytes(ur_flrig_bytes)
    assert_true(ur_rig_rt.joints[l_knee_i].is_hinge and ur_rig_rt.joints[l_elbow_i].is_hinge)
    var fb_mdl = NativeModel()
    for ji in range(len(ur_rig_rt.joints)):
        var nd = NativeNode()
        nd.name = ur_rig_rt.joints[ji].name
        nd.translation = ur_rig_rt.joints[ji].translation
        nd.base_translation = ur_rig_rt.joints[ji].translation
        fb_mdl.nodes.append(nd^)
    for ji in range(len(ur_rig_rt.joints)):
        var p = ur_rig_rt.joints[ji].parent_index
        if p >= 0: fb_mdl.nodes[p].children.append(ji)
        else: fb_mdl.roots.append(ji)
    var fb_ik = FullBodyIkSolver(pelvis_node=0)
    var fp_ik = FootPlantSolver()
    var applied = apply_flrig_v2_to_model_and_ik(ur_rig_rt, fb_mdl, fb_ik, fp_ik)
    assert_true(applied[1] >= 10)
    var knee_lim_idx = -1
    for li in range(len(fb_ik.joint_limits)):
        if fb_ik.joint_limits[li].bone_node == l_knee_i:
            knee_lim_idx = li
            break
    assert_true(knee_lim_idx >= 0 and fb_ik.joint_limits[knee_lim_idx].is_hinge)
    # Attempt illegal hyperextension (-45 deg about +X) + illegal twist (+30 deg about +Y): must clamp to 0 rad, 0 twist!
    var bad_knee_q = (
        Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(-0.78))
        * Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), Float32(0.52))
    ).normalized()
    var clamped_knee = clamp_swing_twist_cone(bad_knee_q, fb_ik.joint_limits[knee_lim_idx])
    var aa_clamped = quat_to_scaled_angle_axis(clamped_knee)
    assert_true(aa_clamped.x >= Float32(-1.0e-3), "#052: HJNT knee limit must block negative hyperextension")
    assert_true(abs(aa_clamped.y) < Float32(1.0e-3) and abs(aa_clamped.z) < Float32(1.0e-3), "#052: HJNT knee limit must eliminate twist/off-axis roll")

    # (b) _compile_flrig_from_state (via eval_rig_pipe_with_mesh "autorig humanoid 16")
    var biped_m = _make_biped_mesh()
    var rp_h = eval_rig_pipe_with_mesh("autorig humanoid 16", biped_m)
    assert_true(rp_h.ok and rp_h.has_flrig)
    var h_rt = load_flrig_bytes(rp_h.flrig_bytes)
    var found_hinge_h = 0
    var found_tight_spine_h = False
    for ji in range(len(h_rt.joints)):
        if h_rt.joints[ji].is_hinge:
            found_hinge_h += 1
        if h_rt.joints[ji].name == "spine" and h_rt.joints[ji].swing_x_rad < Float32(0.60):
            found_tight_spine_h = True
    assert_true(found_hinge_h >= 2, "#052: _compile_flrig_from_state humanoid must calibrate >= 2 knee HJNT hinges")
    assert_true(found_tight_spine_h, "#052: _compile_flrig_from_state humanoid must tighten spine cone limit")

    # (c) extract_rig_pipe_from_native_model on skinned humanoid NativeModel (with non-identity rest rotation on knee!)
    var ext_mdl = fb_mdl.copy()
    ext_mdl.nodes[l_knee_i].rotation = Quat.from_axis_angle(Vec3(0.0, 1.0, 0.0), _PI * Float32(0.5))
    ext_mdl.nodes[l_knee_i].base_rotation = ext_mdl.nodes[l_knee_i].rotation
    var ext_skin = NativeSkin()
    for ji in range(len(ext_mdl.nodes)):
        ext_skin.joints.append(ji)
        var ib = Mat4()
        for c in range(16): ext_skin.inverse_bind.append(ib.values[c])
    ext_mdl.skins.append(ext_skin^)
    var ext_mesh = _make_biped_mesh()
    ext_mesh.skin = 0
    var evc = ext_mesh.vertex_count()
    ext_mesh.joints = List[UInt16](length=evc * 4, fill=UInt16(0))
    ext_mesh.weights = List[Float32](length=evc * 4, fill=Float32(0.0))
    for vi in range(evc): ext_mesh.weights[vi * 4] = Float32(1.0)
    ext_mdl.meshes.append(ext_mesh^)
    var ext_mnd = NativeNode(); ext_mnd.name = "hero_mesh"; ext_mnd.mesh = 0; ext_mnd.skin = 0
    ext_mdl.nodes.append(ext_mnd^); ext_mdl.roots.append(len(ext_mdl.nodes) - 1)
    var ext_bones = List[RigBoneSegment]()
    var ext_rig = FrigRigDef()
    var ext_res = RigPipeResult()
    assert_true(extract_rig_pipe_from_native_model(ext_mdl, "ext_hero", ext_bones, ext_rig, ext_res))
    assert_true(ext_rig.joints[l_knee_i].is_hinge and ext_rig.joints[l_elbow_i].is_hinge, "#052: extract_rig_pipe_from_native_model must calibrate HJNT hinges")
    # Because l_knee_i has +90 deg Y rest rotation, model +X hinge axis maps into local +Z!
    assert_true(abs(ext_rig.joints[l_knee_i].hinge_axis.z) > Float32(0.95), "#052: HJNT hinge axis must transform into non-identity joint rest frame")
    assert_true(ext_rig.joints[spine_i].swing_x_rad < Float32(0.60) and ext_rig.joints[neck_i].swing_x_rad < Float32(0.65))

    # (d) Spatial-grid _fit_interior_point (interior + far exterior endpoints) & parallel _laplacian_smooth_weights (>= 256 verts)
    var dense_mesh = _make_dense_grid_prism_mesh(8, 12, 6)  # ~434 vertices >= 256 threshold
    assert_true(dense_mesh.vertex_count() >= 300)
    var pool52 = JobPool()
    _ = pool52.start(4)
    var pool52_ptr = Optional[Pointer[JobPool, MutAnyOrigin]](
        Pointer[JobPool, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=pool52)))
    )

    var fit_s52 = List[RigBoneSegment]()
    # Include both near-interior point AND far-exterior point (exercises grid shell expansion!)
    fit_s52.append(RigBoneSegment("b0", -1, Vec3(1.50, 0.25, 0.80), Vec3(0.05, 0.60, 0.02), Float32(0.08)))
    fit_s52.append(RigBoneSegment("b1", 0, Vec3(0.05, 0.60, 0.02), Vec3(-0.90, 1.05, -0.60), Float32(0.08)))
    var fit_p52 = fit_s52.copy()
    var ns52 = fit_skeleton_to_mesh_interior(dense_mesh, fit_s52)
    var np52 = fit_skeleton_to_mesh_interior(dense_mesh, fit_p52, pool_opt=pool52_ptr)
    assert_equal(np52, ns52)
    assert_true(ns52 >= 2)
    # Far exterior head (1.50, 0.25, 0.80) must snap cleanly inside prism X in [-0.25, 0.25], Z in [-0.15, 0.15]
    assert_true(abs(fit_s52[0].head.x) <= Float32(0.251) and abs(fit_s52[0].head.z) <= Float32(0.151), "#052: spatial-grid interior fit must snap far-exterior point inside mesh")
    for bi in range(len(fit_s52)):
        assert_true(
            fit_p52[bi].head.x == fit_s52[bi].head.x
            and fit_p52[bi].head.y == fit_s52[bi].head.y
            and fit_p52[bi].head.z == fit_s52[bi].head.z
            and fit_p52[bi].tail.x == fit_s52[bi].tail.x
            and fit_p52[bi].tail.y == fit_s52[bi].tail.y
            and fit_p52[bi].tail.z == fit_s52[bi].tail.z,
            "#052: spatial-grid fit_skeleton_to_mesh_interior parallel must be bit-identical vs serial",
        )

    var geo_bones52 = List[RigBoneSegment]()
    geo_bones52.append(RigBoneSegment("g0", -1, Vec3(0.0, 0.10, 0.0), Vec3(0.0, 0.55, 0.0), Float32(0.10)))
    geo_bones52.append(RigBoneSegment("g1", 0, Vec3(0.0, 0.55, 0.0), Vec3(0.0, 1.10, 0.0), Float32(0.10)))
    var lap_ser = bind_mesh_geodesic_voxel(dense_mesh, geo_bones52, grid_resolution=16, smooth_iterations=3, smooth_lambda=Float32(0.4))
    var lap_par = bind_mesh_geodesic_voxel_parallel(pool52, dense_mesh, geo_bones52, grid_resolution=16, smooth_iterations=3, smooth_lambda=Float32(0.4))
    assert_true(not lap_ser.used_parallel_laplacian)
    assert_true(lap_par.used_parallel_laplacian, "#052: _laplacian_smooth_weights must dispatch parallel workers for vc >= 256")
    assert_equal(len(lap_par.mesh.weights), len(lap_ser.mesh.weights))
    for wi in range(len(lap_ser.mesh.weights)):
        assert_true(
            lap_par.mesh.weights[wi] == lap_ser.mesh.weights[wi],
            "#052: parallel _laplacian_smooth_weights must be 100% bit-identical vs serial",
        )
        assert_equal(Int(lap_par.mesh.joints[wi]), Int(lap_ser.mesh.joints[wi]))
    pool52.stop()


# ---------------------------------------------------------------------------
# 26. v23-C Cutover: #048 One-Path MmController/MmDatabase, #046 Parallel Skin
#     + Tangents + Zero Duplicate Loops, #052 Footless Quadruped/Reeb HJNT
# ---------------------------------------------------------------------------


def test_v23c_mm_cutover_parallel_skin_ragdoll_and_footless_hjnt() raises:
    print("  [26/26] v23-C #048 one-path MmController + JobPool/without_mask, #046 parallel CPU skin/tangents, #052 footless HJNT...")

    # 1. #052: Footless quadruped & 2-bone Reeb HJNT hinge placement on `e_idx` (NOT proximal hip/shoulder `m_idx`)
    var q_res = eval_rig_pipe("template quadruped | build_flrig quad")
    assert_true(q_res.has_flrig and len(q_res.flrig_bytes) > 0)
    var q_rig = load_flrig_bytes(q_res.flrig_bytes)
    var q_hinges = 0
    for ji in range(len(q_rig.joints)):
        ref jd = q_rig.joints[ji]
        if jd.name == "fl_lower" or jd.name == "fr_lower" or jd.name == "rl_lower" or jd.name == "rr_lower":
            assert_true(jd.is_hinge, "#052: footless quadruped lower leg `e_idx` must receive HJNT hinge")
            q_hinges += 1
        elif jd.name == "fl_upper" or jd.name == "fr_upper" or jd.name == "rl_upper" or jd.name == "rr_upper":
            assert_true(not jd.is_hinge, "#052: quadruped proximal hip/shoulder `m_idx` must NOT be locked as 1-DOF hinge")
            assert_true(jd.has_dof_limits, "#052: quadruped proximal hip/shoulder must keep swing-twist cone DOF limits")
    assert_equal(q_hinges, 4)

    # 2-bone Reeb limb chains (leg + arm) with zero child joints on `e_idx`
    var reeb_rig = FrigRigDef("reeb_2bone")
    reeb_rig.joints.append(FrigJointDef("reeb_root", -1, Vec3(0.0, 1.0, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_0_0", 0, Vec3(-0.2, -0.1, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_0_1", 1, Vec3(0.0, -0.45, 0.02)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_1_0", 0, Vec3(0.25, 0.25, 0.0)))
    reeb_rig.joints.append(FrigJointDef("reeb_limb_1_1", 3, Vec3(0.35, 0.0, -0.02)))
    _auto_generate_reeb_ik_chains(reeb_rig)
    assert_true(len(reeb_rig.ik_chains) >= 2)
    var n_cal = calibrate_anatomical_dof_limits(reeb_rig)
    assert_true(n_cal >= 2)
    assert_true(not reeb_rig.joints[1].is_hinge and reeb_rig.joints[1].has_dof_limits, "#052: 2-bone Reeb hip must keep swing-twist cone")
    assert_true(reeb_rig.joints[2].is_hinge, "#052: 2-bone Reeb knee `e_idx` must receive HJNT hinge")
    assert_true(not reeb_rig.joints[3].is_hinge and reeb_rig.joints[3].has_dof_limits, "#052: 2-bone Reeb shoulder must keep swing-twist cone")
    assert_true(reeb_rig.joints[4].is_hinge, "#052: 2-bone Reeb elbow `e_idx` must receive HJNT hinge")

    # 3-bone limb WITH hand (`template arm`: root -> upper_arm -> forearm -> hand) keeps HJNT on `forearm` (`m_idx`)
    var arm_res = eval_rig_pipe("template arm | build_flrig arm")
    var arm_rig = load_flrig_bytes(arm_res.flrig_bytes)
    for ji in range(len(arm_rig.joints)):
        if arm_rig.joints[ji].name == "forearm":
            assert_true(arm_rig.joints[ji].is_hinge, "#052: 3-bone arm must place HJNT on forearm `m_idx`")
        elif arm_rig.joints[ji].name == "hand":
            assert_true(not arm_rig.joints[ji].is_hinge, "#052: 3-bone arm hand `e_idx` must not steal elbow HJNT")

    # 2. #046: `skin_mesh`/`skin_mesh_n`/`skin_mesh_with_tangents` exact parity + live parallel CPU skinning with `m.tangents`
    var sm = NativeModel()
    sm.skin_method = SKIN_LBS
    var nd0 = NativeNode(); nd0.name = "Root"; nd0.mesh = 0; nd0.children.append(1)
    var nd1 = NativeNode(); nd1.name = "Arm"; nd1.translation = Vec3(0.0, 1.0, 0.0); nd1.base_translation = Vec3(0.0, 1.0, 0.0)
    nd1.rotation = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.75))
    sm.nodes.append(nd0^)
    sm.nodes.append(nd1^)
    sm.roots.append(0)
    var sk_def = NativeSkin()
    sk_def.joints = [0, 1]
    var ibm0 = Mat4()
    var ibm1 = trs(Vec3(0.0, -1.0, 0.0), Quat.identity(), Vec3(1.0, 1.0, 1.0))
    for k in range(16):
        sk_def.inverse_bind.append(ibm0.values[k])
    for k in range(16):
        sk_def.inverse_bind.append(ibm1.values[k])
    sm.skins.append(sk_def^)

    var vc = 320  # >= SKIN_PARALLEL_MIN_VERTS (256)
    var mesh = NativeMesh()
    mesh.skin = 0
    mesh.morph_count = 1
    mesh.morph_names = ["corrective"]
    for vi in range(vc):
        var t = Float32(vi) / Float32(vc)
        mesh.positions.append(Float32(0.1) + t * Float32(0.5))
        mesh.positions.append(Float32(1.0) + t * Float32(0.4))
        mesh.positions.append(Float32(0.0))
        mesh.normals.append(Float32(0.0))
        mesh.normals.append(Float32(0.0))
        mesh.normals.append(Float32(1.0))
        mesh.tangents.append(Float32(1.0))
        mesh.tangents.append(Float32(0.0))
        mesh.tangents.append(Float32(0.0))
        mesh.tangents.append(Float32(-1.0) if (vi & 1) == 1 else Float32(1.0))
        mesh.texcoords.append(t)
        mesh.texcoords.append(Float32(0.5))
        mesh.joints.append(UInt16(0)); mesh.joints.append(UInt16(1)); mesh.joints.append(UInt16(0)); mesh.joints.append(UInt16(0))
        mesh.weights.append(Float32(0.3)); mesh.weights.append(Float32(0.5)); mesh.weights.append(Float32(0.0)); mesh.weights.append(Float32(0.0))
        mesh.joints_extra.append(UInt16(1)); mesh.joints_extra.append(UInt16(0)); mesh.joints_extra.append(UInt16(0)); mesh.joints_extra.append(UInt16(0))
        mesh.weights_extra.append(Float32(0.2)); mesh.weights_extra.append(Float32(0.0)); mesh.weights_extra.append(Float32(0.0)); mesh.weights_extra.append(Float32(0.0))
        mesh.morph_positions.append(Float32(0.0)); mesh.morph_positions.append(Float32(0.05)); mesh.morph_positions.append(Float32(0.0))
        mesh.morph_normals.append(Float32(0.0)); mesh.morph_normals.append(Float32(0.0)); mesh.morph_normals.append(Float32(0.0))
        mesh.morph_tangents.append(Float32(0.0)); mesh.morph_tangents.append(Float32(0.3)); mesh.morph_tangents.append(Float32(0.0))
    for ti in range(vc - 2):
        mesh.indices.append(0)
        mesh.indices.append(ti + 1)
        mesh.indices.append(ti + 2)
    sm.meshes.append(mesh^)
    sm.morph_names = ["corrective"]
    sm.morph_weights = [Float32(1.0)]

    var j8_all = List[UInt16](length=vc * 8, fill=UInt16(0))
    var w8_all = List[Float32](length=vc * 8, fill=Float32(0.0))
    for v in range(vc):
        for k in range(4):
            j8_all[v * 8 + k] = sm.meshes[0].joints[v * 4 + k]
            w8_all[v * 8 + k] = sm.meshes[0].weights[v * 4 + k]
            j8_all[v * 8 + 4 + k] = sm.meshes[0].joints_extra[v * 4 + k]
            w8_all[v * 8 + 4 + k] = sm.meshes[0].weights_extra[v * 4 + k]
    var out_sk = skin_mesh(sm, 0, SKIN_LBS)
    var out_skn = skin_mesh_n(sm, 0, SKIN_LBS, j8_all, w8_all, 8)
    var out_skt = skin_mesh_with_tangents(sm, 0, SKIN_LBS)
    assert_equal(len(out_sk), vc * 8)
    assert_equal(len(out_skn), vc * 8)
    assert_equal(len(out_skt), vc * 12)
    for v in range(vc):
        for c in range(3):
            assert_true(out_sk[v * 8 + c] == out_skn[v * 8 + c], "#046: skin_mesh and skin_mesh_n must match bit-for-bit")
            assert_true(out_sk[v * 8 + c] == out_skt[v * 12 + c], "#046: skin_mesh and skin_mesh_with_tangents pos parity")
            assert_true(out_sk[v * 8 + 4 + c] == out_skt[v * 12 + 4 + c], "#046: skin_mesh and skin_mesh_with_tangents nrm parity")
        var exp_w = Float32(-1.0) if (v & 1) == 1 else Float32(1.0)
        assert_true(out_skt[v * 12 + 11] == exp_w, "#046: skin_mesh_with_tangents must preserve tangent handedness w")

    # Exercise live RenderPlugin `extract_scene_meshes` Tier 0 CPU skinning (serial vs JobPool parallel) with `m.tangents`
    var app_s = EngineApp(AppConfig(worker_threads=0))
    AnimPlugin().build(app_s)
    register_render_components(app_s.world)
    var cache_s = app_s.resources.get_ptr_mut[AnimAssetCache]()
    cache_s.value()[unsafe_offset=0].register_model(UInt64(777), sm.copy())
    var e_s = app_s.world.spawn()
    var skc_s = SkeletonComponent(UInt64(777))
    skc_s.skeleton.reset_to_rest(sm)
    skc_s.skeleton.pose.r[1] = Quat.from_axis_angle(Vec3(0.0, 0.0, 1.0), Float32(0.75))
    skc_s.skeleton.pose.morphs[0] = [Float32(1.0)]
    skc_s.skeleton.update_matrices(sm)
    _ = app_s.world.insert[LocalTransform](e_s, LocalTransform(Vec3()))
    _ = app_s.world.insert[SkeletonComponent](e_s, skc_s^)
    _ = app_s.world.insert[MeshRendererComponent](e_s, MeshRendererComponent())

    var ren_ser = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var rw_ser = RenderWorld()
    var st_ser = RenderPluginStateResource()
    extract_scene_meshes(app_s.world, app_s.resources, rw_ser, ren_ser, st_ser, Float32(1.0), pool_opt=None)

    var pool_sk = JobPool()
    _ = pool_sk.start(2)
    var ren_par = ScalableRenderer(RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var rw_par = RenderWorld()
    var st_par = RenderPluginStateResource()
    var pool_sk_opt: Optional[Pointer[JobPool, MutAnyOrigin]] = Pointer[JobPool, MutAnyOrigin](
        unsafe_from_address=Int(Pointer(to=pool_sk))
    )
    extract_scene_meshes(app_s.world, app_s.resources, rw_par, ren_par, st_par, Float32(1.0), pool_opt=pool_sk_opt)
    pool_sk.stop()

    var sk_entry_ser = st_ser.skinned_entries.get(e_s.to_bits()).value().copy()
    var sk_entry_par = st_par.skinned_entries.get(e_s.to_bits()).value().copy()
    var mid_ser = sk_entry_ser.mesh_entry.mesh_id
    var mid_par = sk_entry_par.mesh_entry.mesh_id
    assert_true(mid_ser >= 0 and mid_par >= 0)
    ref cm_ser = ren_ser.cpu_meshes[mid_ser]
    ref cm_par = ren_par.cpu_meshes[mid_par]
    assert_equal(len(cm_ser.tangents), vc * 4)
    assert_equal(len(cm_par.tangents), vc * 4)
    # Tangents must have been rotated + morphed away from bind (1, 0, 0)
    assert_true(abs(cm_par.tangents[1]) > Float32(0.5), "#046: live Tier 0 CPU skinning must deform m.tangents")
    for i in range(vc * 3):
        assert_true(cm_ser.positions[i] == cm_par.positions[i], "#046: parallel CPU skin positions must match serial bit-for-bit")
        assert_true(cm_ser.normals[i] == cm_par.normals[i], "#046: parallel CPU skin normals must match serial bit-for-bit")
    for i in range(vc * 4):
        assert_true(cm_ser.tangents[i] == cm_par.tangents[i], "#046: parallel CPU skin tangents must match serial bit-for-bit")
    ren_ser.shutdown()
    ren_par.shutdown()
    app_s.shutdown()

    # 3. #048: One-Path `MmDatabase.bake_clip_features`, `MmController` foot-lock/stride-warp/zero-alloc `_trns_contacts`,
    #    `_sys_anim_update` `without_mask` skip, & parallel `_sys_anim_motion_matching` with upper-body layers
    var b_skel = mm_stick_biped_skeleton()
    var db_b = MmDatabaseBuilder(b_skel.copy())
    var clip_w = RetargetClip(b_skel.copy(), Float32(60.0))
    for f in range(40):
        var rots = List[Quat](length=b_skel.count(), fill=Quat.identity())
        clip_w.root.append(Vec3(0.0, 0.95, Float32(f) * Float32(0.03)))
        clip_w.rotations.append(rots^)
    db_b.add_clip(clip_w, mirror=False, stance=STANCE_GROUND)
    var mm_db = db_b.finish()

    # Verify NativeModel `MmDatabase.bake_clip_features` directly on a NativeModel
    var baked_mdl = mm_stick_biped_model(mm_db)
    var upper_bone = 4 if len(baked_mdl.nodes) > 4 else len(baked_mdl.nodes) - 1
    var upper_rot = Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.1))
    var base_clip = NativeAnimation()
    base_clip.name = "walk_native"
    base_clip.duration = Float32(0.6)
    var ch_root = NativeChannel()
    ch_root.node = 1
    ch_root.path = 0
    ch_root.times = [Float32(0.0), Float32(0.6)]
    ch_root.values = [Float32(0.0), Float32(0.95), Float32(0.0), Float32(0.0), Float32(0.95), Float32(1.2)]
    base_clip.channels.append(ch_root^)
    baked_mdl.animations.append(base_clip^)
    baked_mdl.animations.append(_make_rot_clip("upper_aim", upper_bone, upper_rot))

    var mm_db_baked = MmDatabase()
    mm_db_baked.bake_clip_features(
        baked_mdl,
        0,
        hip_node=1,
        left_foot_node=mm_db.bone_left_foot,
        right_foot_node=mm_db.bone_right_foot,
        sample_fps=Float32(60.0),
        stance_tag=STANCE_GROUND,
    )
    assert_true(mm_db_baked.nframes >= 30 and mm_db_baked.nfeatures == 27)
    assert_equal(len(mm_db_baked.model_bone_map()), mm_db_baked.nbones)

    var cfg_mm = MmControllerConfig()
    cfg_mm.ignore_range_end = 2
    cfg_mm.ignore_surrounding = 2
    var mc_check = MmController(mm_db.copy(), cfg_mm)
    assert_equal(len(mc_check._trns_contacts), 2, "#048: MmController must own persistent _trns_contacts scratch")

    # Parallel ECS test with 4 MotionMatchingComponent entities on JobPool(2):
    # - `_sys_anim_update` skips them (`without_mask` -> base `clip_time == 0.0`)
    # - `_sys_anim_motion_matching` runs in parallel and blends/advances upper-body layer (`advance_layers=True`)
    var g_mm_l = AnimGraphDef()
    var st_mm = StateDef()
    st_mm.name = "BaseWalk"
    st_mm.clip = 0
    g_mm_l.states.append(st_mm^)
    var mdef_mm = MaskDef()
    mdef_mm.name = "upper"
    mdef_mm.bones.append(baked_mdl.nodes[upper_bone].name)
    mdef_mm.weights.append(Float32(1.0))
    mdef_mm.children = False
    g_mm_l.masks.append(mdef_mm^)
    var lyr_mm = LayerDef()
    lyr_mm.name = "AimLayer"
    lyr_mm.clip = 1
    lyr_mm.mask = 0
    lyr_mm.fade = Float32(0.0)
    lyr_mm.weight = Float32(1.0)
    g_mm_l.layers.append(lyr_mm^)
    var clips_mm: List[ClipInfo] = [
        ClipInfo("walk_native", Float32(0.6), True, Float32(1.0)),
        ClipInfo("upper_aim", Float32(1.0), True, Float32(1.0)),
    ]

    var app_mm = EngineApp(AppConfig(worker_threads=2))
    AnimPlugin().build(app_mm)
    var acache_mm = app_mm.resources.get_ptr_mut[AnimAssetCache]()
    acache_mm.value()[unsafe_offset=0].register_model(UInt64(9801), baked_mdl.copy())
    acache_mm.value()[unsafe_offset=0].register_graph(UInt64(9802), g_mm_l.copy(), clips_mm.copy())

    var ents_mm = List[Entity]()
    for ei in range(4):
        var ent = app_mm.world.spawn()
        var skc = SkeletonComponent(UInt64(9801))
        skc.skeleton = SkeletonInstance(len(baked_mdl.nodes))
        skc.skeleton.reset_to_rest(baked_mdl)
        var mmc = MotionMatchingComponent()
        mmc.clamp_to_kcc = False
        mmc.desired_vel_world = Vec3(0.0, 0.0, Float32(1.2) + Float32(ei) * Float32(0.1))
        var b2n = List[Int](capacity=mm_db.nbones)
        for bi in range(mm_db.nbones):
            b2n.append(bi)
        mmc.attach_mm_controller(MmController(mm_db.copy(), cfg_mm), b2n^, use_lmm=False)
        var ac = AnimatorComponent(UInt64(9802))
        _ = app_mm.world.insert[LocalTransform](ent, LocalTransform(Vec3(Float32(ei) * Float32(2.0), 0.0, 0.0)))
        _ = app_mm.world.insert[SkeletonComponent](ent, skc^)
        _ = app_mm.world.insert[MotionMatchingComponent](ent, mmc^)
        _ = app_mm.world.insert[AnimatorComponent](ent, ac^)
        ents_mm.append(ent)

    for _ in range(4):
        app_mm.step_one_frame(Float32(1.0 / 60.0))

    for ei in range(4):
        var ac_p = app_mm.world.get_ptr[AnimatorComponent](ents_mm[ei])
        var sk_p = app_mm.world.get_ptr[SkeletonComponent](ents_mm[ei])
        assert_true(Bool(ac_p) and Bool(sk_p))
        assert_true(
            ac_p.value()[unsafe_offset=0].animator.clip_time == Float32(0.0),
            "#048: _sys_anim_update without_mask must skip MotionMatchingComponent base graph evaluation",
        )
        assert_true(
            len(ac_p.value()[unsafe_offset=0].animator.layers) == 1
            and ac_p.value()[unsafe_offset=0].animator.layers[0].time > Float32(0.04),
            "#048: _sys_anim_motion_matching must advance upper-body layers via advance_layers=True",
        )
        var q_up = sk_p.value()[unsafe_offset=0].skeleton.pose.r[upper_bone]
        assert_true(
            abs(q_up.dot(upper_rot)) > Float32(0.98),
            "#048: parallel _sys_anim_motion_matching must blend upper-body layer onto all 4 entities",
        )
    app_mm.shutdown()


def main() raises:
    print("=== Flint v5 v14-D..v23-C Character Animation & Rig-Pipe Suite ===")
    test_rig_pipe_native_skin_glb_and_hygiene()
    test_soma_rest_local_and_multiperson_rgbmocap_tracking()
    test_kimodo_hoisted_conditioning_determinism()
    test_anim_runtime_unification()
    test_v15d_kimodo_worker_race_safety_and_off_thread_text()
    test_v15d_unirig_yup_zup_roundtrip()
    test_v15d_mm_stances_simd8_animator_layers_and_sub_sm()
    test_v15d_apparel_8bone_manifest_autobind_rollback_and_async_a2f()
    test_v16d_8inf_skinning_and_crossfade_ahead()
    test_v16d_two_hand_grip_ik_and_unified_limits()
    test_v16d_physical_anim_single_eval_and_modular_apparel()
    test_v16d_reeb_graph_medial_skeleton_forking()
    test_v17d_w_consistent_nullspace_ik_rig_limits_and_skeleton_guard()
    test_v17d_reeb_ik_chains_multimesh_8inf_cor_and_unirig()
    test_v17d_kimodo_multi_window_600f_and_conditioning_params()
    test_v18d_hinge_jacobian_clamp_mask_fabrik_and_fbik_codec()
    test_v18d_ik_roles_leg_only_footplant_glb_skin_and_unirig_skip()
    test_v19d_live_chain_ik_v4_codec_asymmetric_hinge_and_scratch()
    test_v19d_multichannel_post_ik_correctives()
    test_v19d_kimodo_zero_alloc_scratch_and_lru_cache()
    test_v20d_multi_primitive_extra_morph_nodes_and_v3_codec()
    test_v20d_flrig_hjnt_hinge_persistence_and_planar_fabrik()
    test_v20d_multi_skin_joint_remapping_and_mia_preservation()
    test_v21d_parallel_skinning_sub_sm_rotated_pole_and_winding_bvh()
    test_v22c_named_sub_sm_spring_tree_hjnt_and_spatial_grid()
    test_v23c_mm_cutover_parallel_skin_ragdoll_and_footless_hjnt()
    print("[PASS] test_flint_v5_character_anim (all 26 v14-D..v23-C suites verified)")
