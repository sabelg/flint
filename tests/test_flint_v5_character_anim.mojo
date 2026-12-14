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
from flint.anim.apparel_transfer import TransferConfig, transfer_skin_weights
from flint.anim.facial import (
    ARKIT_JAW_OPEN,
    Audio2FaceResource,
    FacialRigComponent,
    VoiceMorphStream,
)
from flint.anim.flrig import FrigRigDef
from flint.anim.geodesic_rig import RigBoneSegment, bind_mesh_geodesic_voxel
from flint.anim.graph import (
    AnimGraphDef,
    BlendNodeDef,
    BlendSampleDef,
    BlendSpaceDef,
    Condition,
    LayerDef,
    MaskDef,
    OP_GE,
    OP_LT,
    ROOT_EXTRACT,
    StateDef,
)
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
    PhysicalAnimComponent,
    PostIkDeformationComponent,
    SecondaryMotionComponent,
    SkeletonComponent,
    register_anim_codecs,
    register_anim_components,
)
from flint.anim.pose import SkeletonInstance
from flint.anim.ragdoll import ArticulatedLimbDef
from flint.anim.retarget import RetargetClip
from flint.anim.retarget_ik import soma_rest_local
from flint.anim.rig_pipe import (
    RigPipeResult,
    eval_rig_pipe_with_mesh,
    extract_rig_pipe_from_native_model,
    rig_pipe_spec,
    ur_skeleton_to_flrig,
)
from flint.anim.soma_retarget import retarget_soma, retarget_soma_unified
from flint.anim.spring_bones import DirectSpringChain
from flint.anim.sync import ClipInfo
from flint.app.engine_app import AppConfig, EngineApp, STAGE_UPDATE
from flint.assets.glb_native import parse_native_glb
from flint.assets.manifest import (
    AssetManifest,
    ManifestCorrective,
    ManifestRbfCenter,
    ManifestRbfDriver,
)
from flint.assets.model import (
    NativeAnimation,
    NativeChannel,
    NativeMesh,
    NativeModel,
    NativeNode,
    NativeSkin,
)
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Mat4
from flint.ecs.world import Entity
from flint.ml.kimodo import (
    KIMODO_FEATURES,
    Kimodo,
    KimodoConditioner,
)
from flint.ml.kimodo_text import KimodoTextEncoder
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
from flint.ml.unirig_rig import bake_native_model, skin_baked_model
from flint.physics.character import CharacterController
from flint.scene.scene import ComponentRegistry
from flint.scene.transform_hierarchy import LocalTransform
from flint.platform.input import InputState
from flint.platform.os import file_size, read_bytes, remove_file, write_bytes
from flint.procedural.brush_level import BrushLevel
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
    assert_true(spec.find("load_glb") >= 0, "rig_pipe_spec must document load_glb")
    assert_true(spec.find("autorig") >= 0, "rig_pipe_spec must document autorig")
    assert_true(spec.find("unirig") >= 0, "rig_pipe_spec must document autorig unirig")
    assert_true(spec.find("mia") >= 0, "rig_pipe_spec must document autorig mia")
    assert_true(spec.find("geodesic") >= 0, "rig_pipe_spec must document autorig geodesic")
    assert_true(spec.find("save_glb") >= 0, "rig_pipe_spec must document save_glb")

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

    # (c) voxel_skin fallback clears stale joints_extra/weights_extra and recomputes CoR
    var stale_mesh = biped.copy()
    var vc = stale_mesh.vertex_count()
    stale_mesh.joints_extra = List[UInt16](length=vc * 4, fill=UInt16(7))
    stale_mesh.weights_extra = List[Float32](length=vc * 4, fill=Float32(0.25))
    stale_mesh.centers = List[Float32](length=vc * 3, fill=Float32(999.0))
    var rp_uni = eval_rig_pipe_with_mesh("autorig unirig /tmp/no_such_unirig_v14d 20", stale_mesh)
    assert_true(rp_uni.ok and rp_uni.has_bound_mesh)
    assert_equal(rp_uni.autorig_mode, "unirig_voxel_skin")
    assert_equal(len(rp_uni.bound_mesh.joints_extra), 0, "voxel_skin fallback must clear stale joints_extra")
    assert_equal(len(rp_uni.bound_mesh.weights_extra), 0, "voxel_skin fallback must clear stale weights_extra")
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


def main() raises:
    print("=== Flint v5 v14-D + v15-D Character Animation & Rig-Pipe Suite ===")
    test_rig_pipe_native_skin_glb_and_hygiene()
    test_soma_rest_local_and_multiperson_rgbmocap_tracking()
    test_kimodo_hoisted_conditioning_determinism()
    test_anim_runtime_unification()
    test_v15d_kimodo_worker_race_safety_and_off_thread_text()
    test_v15d_unirig_yup_zup_roundtrip()
    test_v15d_mm_stances_simd8_animator_layers_and_sub_sm()
    test_v15d_apparel_8bone_manifest_autobind_rollback_and_async_a2f()
    print("[PASS] test_flint_v5_character_anim (all 8 v14-D + v15-D suites verified)")
