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

from flint.anim.facial import ARKIT_JAW_OPEN, FacialRigComponent, VoiceMorphStream
from flint.anim.geodesic_rig import RigBoneSegment, bind_mesh_geodesic_voxel
from flint.anim.mm_controller import MmController, MmControllerConfig, MmInput, mm_stick_biped_model, mm_stick_biped_skeleton
from flint.anim.mm_database import MmDatabase
from flint.anim.mocap_types import (
    MbClip,
    MbVec3,
    MocapBBox,
    soma77_skeleton,
)
from flint.anim.motion_matching import (
    MotionMatchingComponent,
    STANCE_GROUND,
    STANCE_MELEE,
)
from flint.anim.plugin import AnimPlugin
from flint.anim.pose import SkeletonInstance
from flint.anim.retarget_ik import soma_rest_local
from flint.anim.rig_pipe import eval_rig_pipe_with_mesh, rig_pipe_spec
from flint.anim.soma_retarget import retarget_soma, retarget_soma_unified
from flint.app.engine_app import AppConfig, EngineApp, STAGE_UPDATE
from flint.assets.glb_native import parse_native_glb
from flint.assets.model import NativeMesh, NativeModel, NativeNode, NativeSkin
from flint.core.math import Quat, Vec3
from flint.core.transform import Mat4
from flint.ecs.world import Entity
from flint.ml.kimodo import (
    KIMODO_FEATURES,
    Kimodo,
    KimodoConditioner,
)
from flint.ml.onnx import OnnxModel
from flint.ml.rgbmocap import (
    bbox_from_keypoints_2d,
    resolve_selected_track,
    select_track_boxes_for_frames,
    track_person_boxes,
)
from flint.ml.tensor import DT_F32, DT_I64
from flint.physics.character import CharacterController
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


def main() raises:
    print("=== Flint v5 v14-D Character Animation & Rig-Pipe Suite ===")
    test_rig_pipe_native_skin_glb_and_hygiene()
    test_soma_rest_local_and_multiperson_rgbmocap_tracking()
    test_kimodo_hoisted_conditioning_determinism()
    test_anim_runtime_unification()
    print("[PASS] test_flint_v5_character_anim (all 4 v14-D suites verified)")
