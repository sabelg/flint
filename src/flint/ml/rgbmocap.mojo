"""Commercial-safe, backend-agnostic RGBMocap pipeline in pure Mojo (`flint.ml.rgbmocap`).

Inspired by `toyxyz_RGBMocap` (MIT), this module provides a unified monocular video-to-3D-motion
pipeline with zero C/C++ dependencies and commercial-safe model backends:

  - `MOCAP_BACKEND_GEMX` (0): NVIDIA GEM-X / SOMA-X (Apache-2.0 code, NVIDIA Open Model weights;
    gravity-view world rollout on the 77-joint SOMA-X humanoid skeleton).
  - `MOCAP_BACKEND_RTMPOSE_MBERT` (1): RTMPose + MotionBERT (Apache-2.0 / MIT; fixed-camera 2D->3D).

All model weights live outside the repository (probed non-destructively via
`probe_mocap_backends`). `generate_demo_mocap_take` synthesizes a deterministic 77-joint SOMA-X
walk + turn + wave take with realistic micro-jitter, ~6.5 cm stance foot slide, two tracked
subjects, per-frame confidence dips, and a moving camera frustum so Flint Studio's MoCap panel,
motion cleanup filters, and BVH/NativeAnimation exporters work immediately with zero checkpoints.
"""

from std.math import sqrt, abs, min, max
from flint.core.math import Vec3, Quat
from flint.core.detmath import det_sin, det_cos
from flint.platform.os import env_value, file_size, is_directory, make_dirs, parent_directory, write_file_durable
from flint.assets.glb_writer import encode_native_glb
from flint.assets.model import NativeAnimation, NativeModel, NativeNode
from flint.anim.mocap_types import (
    GX_JOINTS,
    MOCAP_BACKEND_GEMX,
    MOCAP_BACKEND_RTMPOSE_MBERT,
    MbClip,
    MbQuat,
    MbSkeleton,
    MbVec3,
    MbXform,
    MocapBBox,
    MocapBackendInfo,
    MocapCameraPose,
    MocapFrame,
    MocapTake,
    MocapTrack,
    SOMA77_CHEST,
    SOMA77_HEAD,
    SOMA77_HIPS,
    SOMA77_LEFT_ARM,
    SOMA77_LEFT_FOOT,
    SOMA77_LEFT_FOREARM,
    SOMA77_LEFT_HAND,
    SOMA77_LEFT_LEG,
    SOMA77_LEFT_SHIN,
    SOMA77_LEFT_SHOULDER,
    SOMA77_LEFT_TOE_BASE,
    SOMA77_NECK1,
    SOMA77_NECK2,
    SOMA77_RIGHT_ARM,
    SOMA77_RIGHT_FOOT,
    SOMA77_RIGHT_FOREARM,
    SOMA77_RIGHT_HAND,
    SOMA77_RIGHT_LEG,
    SOMA77_RIGHT_SHIN,
    SOMA77_RIGHT_SHOULDER,
    SOMA77_RIGHT_TOE_BASE,
    SOMA77_SPINE1,
    SOMA77_SPINE2,
    soma77_skeleton,
    soma78_parents,
    soma78_t_pose_orient,
    world_pose,
)
from flint.ml.gemx import (
    GxFrame,
    Gemx,
    GemxMotion,
    gemx_clip,
    write_bvh,
    clip_to_native_animation,
)
from flint.ml.onnx import OnnxModel
from flint.ml.tensor import Tensor


# ---------------------------------------------------------------- backend discovery


def _join_path(base: String, sub: String) -> String:
    if base.byte_length() == 0:
        return sub
    if sub.byte_length() == 0:
        return base
    if base.endswith("/"):
        return base + sub
    return base + "/" + sub


def _count_present_files(dir_path: String, files: List[String]) -> Int:
    if dir_path.byte_length() == 0 or not is_directory(dir_path, follow_symlinks=True):
        return 0
    var present = 0
    for i in range(len(files)):
        if file_size(_join_path(dir_path, files[i])) > 0:
            present += 1
    return present


def _probe_candidate_dirs(
    candidates: List[String],
    files: List[String],
    default_hint: String,
    export_hint: String,
) -> Tuple[Bool, String]:
    var total = len(files)
    var best_present = 0
    var best_dir = default_hint
    for i in range(len(candidates)):
        var d = candidates[i]
        if d.byte_length() == 0:
            continue
        var present = _count_present_files(d, files)
        if present == total and total > 0:
            return (True, "Weights Ready (" + d + ")")
        if present > best_present:
            best_present = present
            best_dir = d
    if best_present > 0:
        return (
            False,
            "Partial weights ("
            + String(best_present)
            + "/"
            + String(total)
            + ") in "
            + best_dir
            + " — "
            + export_hint,
        )
    return (
        False,
        "Cache empty (" + best_dir + ") — " + export_hint,
    )


def find_gemx_model_dir(cache_root: String = "") -> String:
    """Returns the first directory holding all 3 GEM-X ONNX checkpoints, or ""."""
    var env_cache = env_value("FLINT_MODEL_CACHE")
    var home = env_value("HOME")
    var gemx_dir_env = env_value("GEMX_DIR")
    var gemx_files: List[String] = [
        "gemx_vitpose.onnx",
        "gemx_pose.onnx",
        "gemx_motion.onnx",
    ]
    var dirs = List[String]()
    if cache_root.byte_length() > 0:
        dirs.append(_join_path(cache_root, "gemx"))
        dirs.append(cache_root)
    else:
        if env_cache.byte_length() > 0:
            dirs.append(_join_path(env_cache, "gemx"))
        if home.byte_length() > 0:
            dirs.append(_join_path(home, ".cache/flint/models/gemx"))
            dirs.append(_join_path(home, ".cache/gemx"))
        if gemx_dir_env.byte_length() > 0:
            dirs.append(gemx_dir_env)
    for i in range(len(dirs)):
        if _count_present_files(dirs[i], gemx_files) == len(gemx_files):
            return dirs[i]
    return String()


def probe_mocap_backends(cache_root: String = "") -> List[MocapBackendInfo]:
    """Probe local model caches for commercial-safe RGBMocap backends without throwing.

    Search order when `cache_root` is empty:
      1. `$FLINT_MODEL_CACHE/<subdir>`
      2. `$HOME/.cache/flint/models/<subdir>`
      3. `$HOME/.cache/gemx` and `$GEMX_DIR` (for GEM-X)
    """
    var env_cache = env_value("FLINT_MODEL_CACHE")
    var home = env_value("HOME")
    var gemx_dir_env = env_value("GEMX_DIR")
    var default_root = String("~/.cache/flint/models")
    if cache_root.byte_length() > 0:
        default_root = cache_root
    elif env_cache.byte_length() > 0:
        default_root = env_cache
    elif home.byte_length() > 0:
        default_root = _join_path(home, ".cache/flint/models")

    # Backend 0: GEM-X / SOMA-X
    var gemx_files: List[String] = [
        "gemx_vitpose.onnx",
        "gemx_pose.onnx",
        "gemx_motion.onnx",
    ]
    var gemx_dirs = List[String]()
    if cache_root.byte_length() > 0:
        gemx_dirs.append(_join_path(cache_root, "gemx"))
        gemx_dirs.append(cache_root)
    else:
        if env_cache.byte_length() > 0:
            gemx_dirs.append(_join_path(env_cache, "gemx"))
        if home.byte_length() > 0:
            gemx_dirs.append(_join_path(home, ".cache/flint/models/gemx"))
            gemx_dirs.append(_join_path(home, ".cache/gemx"))
        if gemx_dir_env.byte_length() > 0:
            gemx_dirs.append(gemx_dir_env)
    var gemx_default = _join_path(default_root, "gemx")
    var gemx_probe = _probe_candidate_dirs(
        gemx_dirs,
        gemx_files,
        gemx_default,
        "export via tools/gemx/export.py or preview Demo",
    )
    var gemx_info = MocapBackendInfo(
        MOCAP_BACKEND_GEMX,
        "GEM-X / SOMA-X",
        "Apache-2.0 / NVIDIA Open Model",
        True,
        "gemx",
        gemx_files^,
        gemx_probe[0],
        gemx_probe[1],
        True,
    )

    # Backend 1: RTMPose + MotionBERT (Pure-Mojo ONNX SimCC 2D + DSTFormer 3D lifting runner)
    var rtm_files: List[String] = [
        "rtmpose_body.onnx",
        "motionbert_dstformer.onnx",
    ]
    var rtm_dirs = List[String]()
    if cache_root.byte_length() > 0:
        rtm_dirs.append(_join_path(cache_root, "rtmpose_mbert"))
        rtm_dirs.append(cache_root)
    else:
        if env_cache.byte_length() > 0:
            rtm_dirs.append(_join_path(env_cache, "rtmpose_mbert"))
        if home.byte_length() > 0:
            rtm_dirs.append(_join_path(home, ".cache/flint/models/rtmpose_mbert"))
    var rtm_default = _join_path(default_root, "rtmpose_mbert")
    var rtm_probe = _probe_candidate_dirs(
        rtm_dirs,
        rtm_files,
        rtm_default,
        "place rtmpose_body.onnx & motionbert_dstformer.onnx in cache dir or preview Demo",
    )
    var rtm_info = MocapBackendInfo(
        MOCAP_BACKEND_RTMPOSE_MBERT,
        "RTMPose + MotionBERT",
        "Apache-2.0 / MIT",
        True,
        "rtmpose_mbert",
        rtm_files^,
        rtm_probe[0],
        rtm_probe[1],
        True,
    )

    var out = List[MocapBackendInfo](capacity=2)
    out.append(gemx_info^)
    out.append(rtm_info^)
    return out^


# ---------------------------------------------------------------- multi-person tracking


def bbox_iou(a: MocapBBox, b: MocapBBox) -> Float32:
    """Intersection-over-Union of two axis-aligned boxes in [0, 1]."""
    var ix0 = max(a.x0, b.x0)
    var iy0 = max(a.y0, b.y0)
    var ix1 = min(a.x1, b.x1)
    var iy1 = min(a.y1, b.y1)
    var iw = max(Float32(0.0), ix1 - ix0)
    var ih = max(Float32(0.0), iy1 - iy0)
    var inter = iw * ih
    if inter <= Float32(0.0):
        return Float32(0.0)
    var denom = a.area() + b.area() - inter
    if denom <= Float32(1e-6):
        return Float32(0.0)
    return inter / denom


def track_person_boxes(
    detections_per_frame: List[List[MocapBBox]],
    iou_threshold: Float32 = 0.30,
    max_missed_frames: Int = 8,
) -> List[MocapTrack]:
    """Pure-Mojo greedy IoU multi-person tracker across frames.

    Links per-frame detections into persistent `MocapTrack` identities with occlusion tolerance
    (`max_missed_frames`). Marks the primary track (longest span, breaking ties by mean confidence)
    as `active = True`.
    """
    var tracks = List[MocapTrack]()
    var last_frame = List[Int]()
    var last_box = List[MocapBBox]()
    var next_id = 1

    for f in range(len(detections_per_frame)):
        var n_det = len(detections_per_frame[f])
        if n_det == 0:
            continue
        var det_matched = List[Bool](length=n_det, fill=False)
        var n_trk = len(tracks)
        var trk_matched = List[Bool](length=n_trk, fill=False)

        # Greedy global max-IoU assignment among recently active tracks
        while True:
            var best_iou = iou_threshold
            var best_t = -1
            var best_d = -1
            for t in range(n_trk):
                if trk_matched[t]:
                    continue
                if f - last_frame[t] > max_missed_frames:
                    continue
                for d in range(n_det):
                    if det_matched[d]:
                        continue
                    var iou = bbox_iou(last_box[t], detections_per_frame[f][d])
                    if iou > best_iou:
                        best_iou = iou
                        best_t = t
                        best_d = d
            if best_t < 0 or best_d < 0:
                break
            var box = detections_per_frame[f][best_d]
            tracks[best_t].frames.append(f)
            tracks[best_t].boxes.append(box)
            last_frame[best_t] = f
            last_box[best_t] = box
            trk_matched[best_t] = True
            det_matched[best_d] = True

        # Spawn new tracks for unmatched detections
        for d in range(n_det):
            if det_matched[d]:
                continue
            var box = detections_per_frame[f][d]
            var trk = MocapTrack(next_id)
            next_id += 1
            trk.frames.append(f)
            trk.boxes.append(box)
            tracks.append(trk^)
            last_frame.append(f)
            last_box.append(box)

    # Finalize mean confidence and pick primary active track
    var primary_idx = -1
    var primary_score = Float32(-1.0)
    for t in range(len(tracks)):
        var count = len(tracks[t].boxes)
        var conf_sum = Float32(0.0)
        for k in range(count):
            conf_sum += tracks[t].boxes[k].confidence
        tracks[t].mean_confidence = conf_sum / Float32(count) if count > 0 else Float32(0.0)
        tracks[t].active = False
        var score = Float32(count) * (Float32(0.5) + Float32(0.5) * tracks[t].mean_confidence)
        if score > primary_score:
            primary_score = score
            primary_idx = t
    if primary_idx >= 0:
        tracks[primary_idx].active = True
    return tracks^


def bbox_from_keypoints_2d(
    kpts_17: List[Float32],
    width: Int,
    height: Int,
    fallback: MocapBBox,
    conf_thresh: Float32 = Float32(0.25),
    pad_frac: Float32 = Float32(0.15),
) -> MocapBBox:
    """Derives a padded, image-clamped person bounding box from 17 2D `(x, y, conf)` keypoints."""
    if len(kpts_17) < 51 or width <= 0 or height <= 0:
        return fallback
    var fw = Float32(width)
    var fh = Float32(height)
    var min_x = fw
    var min_y = fh
    var max_x = Float32(0.0)
    var max_y = Float32(0.0)
    var conf_sum = Float32(0.0)
    var count = 0
    for j in range(17):
        var x = kpts_17[j * 3 + 0]
        var y = kpts_17[j * 3 + 1]
        var c = kpts_17[j * 3 + 2]
        if c >= conf_thresh:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
            conf_sum += c
            count += 1
    if count < 3:
        min_x = fw
        min_y = fh
        max_x = Float32(0.0)
        max_y = Float32(0.0)
        conf_sum = Float32(0.0)
        count = 0
        for j in range(17):
            var x = kpts_17[j * 3 + 0]
            var y = kpts_17[j * 3 + 1]
            var c = kpts_17[j * 3 + 2]
            if c > Float32(0.0):
                min_x = min(min_x, x)
                min_y = min(min_y, y)
                max_x = max(max_x, x)
                max_y = max(max_y, y)
                conf_sum += c
                count += 1
    if count < 2:
        return fallback
    var span_x = max_x - min_x
    var span_y = max_y - min_y
    if span_x < Float32(2.0) and span_y < Float32(2.0):
        return fallback
    var pad = max(Float32(8.0), max(span_x, span_y) * max(Float32(0.0), pad_frac))
    var x0 = max(Float32(0.0), min_x - pad)
    var y0 = max(Float32(0.0), min_y - pad)
    var x1 = min(fw, max_x + pad)
    var y1 = min(fh, max_y + pad)
    var min_dim = max(Float32(16.0), min(fw, fh) * Float32(0.05))
    if x1 - x0 < min_dim:
        var cx = (x0 + x1) * Float32(0.5)
        x0 = max(Float32(0.0), cx - min_dim * Float32(0.5))
        x1 = min(fw, x0 + min_dim)
    if y1 - y0 < min_dim:
        var cy = (y0 + y1) * Float32(0.5)
        y0 = max(Float32(0.0), cy - min_dim * Float32(0.5))
        y1 = min(fh, y0 + min_dim)
    return MocapBBox(x0, y0, x1, y1, _clamp01(conf_sum / Float32(count)))


def resolve_selected_track(mut tracks: List[MocapTrack], selected_track_id: Int = -1) -> Int:
    """Marks the requested `selected_track_id` active (or preserves the primary track when `< 0`
    or not found) and returns the resolved track ID (or 1 when `tracks` is empty)."""
    var n = len(tracks)
    if n == 0:
        return selected_track_id if selected_track_id > 0 else 1
    var chosen = -1
    if selected_track_id > 0:
        for i in range(n):
            if tracks[i].track_id == selected_track_id:
                chosen = i
                break
    if chosen < 0:
        for i in range(n):
            if tracks[i].active:
                chosen = i
                break
    if chosen < 0:
        chosen = 0
    for i in range(n):
        tracks[i].active = (i == chosen)
    return tracks[chosen].track_id


def select_track_boxes_for_frames(
    tracks: List[MocapTrack],
    num_frames: Int,
    selected_track_id: Int,
    fallback_box: MocapBBox,
) -> Tuple[Int, List[MocapBBox]]:
    """Extracts dense per-frame bounding boxes for `selected_track_id` (interpolating across
    occluded gaps and clamping leading/trailing frames) and returns `(resolved_track_id, boxes)`."""
    var nf = max(0, num_frames)
    var out = List[MocapBBox](length=nf, fill=fallback_box)
    if nf == 0 or len(tracks) == 0:
        return (selected_track_id if selected_track_id > 0 else 1, out^)
    var chosen = -1
    if selected_track_id > 0:
        for i in range(len(tracks)):
            if tracks[i].track_id == selected_track_id:
                chosen = i
                break
    if chosen < 0:
        for i in range(len(tracks)):
            if tracks[i].active:
                chosen = i
                break
    if chosen < 0:
        chosen = 0
    ref trk = tracks[chosen]
    var obs_n = min(len(trk.frames), len(trk.boxes))
    if obs_n == 0:
        return (trk.track_id, out^)
    var has_obs = List[Bool](length=nf, fill=False)
    for k in range(obs_n):
        var fi = trk.frames[k]
        if fi >= 0 and fi < nf:
            out[fi] = trk.boxes[k]
            has_obs[fi] = True
    # Fill leading/trailing and linearly interpolate across occluded gaps
    var first_f = -1
    for f in range(nf):
        if has_obs[f]:
            first_f = f
            break
    if first_f < 0:
        return (trk.track_id, out^)
    for f in range(first_f):
        out[f] = out[first_f]
    var prev_f = first_f
    for f in range(first_f + 1, nf):
        if has_obs[f]:
            if f > prev_f + 1:
                var b0 = out[prev_f]
                var b1 = out[f]
                var span = Float32(f - prev_f)
                for g in range(prev_f + 1, f):
                    var t = Float32(g - prev_f) / span
                    out[g] = MocapBBox(
                        b0.x0 + (b1.x0 - b0.x0) * t,
                        b0.y0 + (b1.y0 - b0.y0) * t,
                        b0.x1 + (b1.x1 - b0.x1) * t,
                        b0.y1 + (b1.y1 - b0.y1) * t,
                        b0.confidence + (b1.confidence - b0.confidence) * t,
                    )
            prev_f = f
    for f in range(prev_f + 1, nf):
        out[f] = out[prev_f]
    return (trk.track_id, out^)


# ---------------------------------------------------------------- conversion helpers


def _mb_to_vec3(v: MbVec3) -> Vec3:
    return Vec3(v.x, v.y, v.z)


def _vec3_to_mb(v: Vec3) -> MbVec3:
    return MbVec3(v.x, v.y, v.z)


def _mb_to_quat(q: MbQuat) -> Quat:
    return Quat(q.x, q.y, q.z, q.w)


def _quat_to_mb(q: Quat) -> MbQuat:
    return MbQuat(q.x, q.y, q.z, q.w)


def _estimate_contact_foot_slide_cm(frames: List[MocapFrame], left_idx: Int, right_idx: Int) -> Float32:
    """Measure average horizontal travel (cm) during flagged foot-contact spans."""
    var n = len(frames)
    if n < 2 or left_idx < 0 or right_idx < 0:
        return Float32(0.0)
    var total_slide_m = Float32(0.0)
    var spans = 0
    for side in range(2):
        var j_idx = left_idx if side == 0 else right_idx
        var f = 0
        while f < n:
            var in_contact = frames[f].left_foot_contact if side == 0 else frames[f].right_foot_contact
            if not in_contact or j_idx >= len(frames[f].joint_positions):
                f += 1
                continue
            var start = f
            var travel = Float32(0.0)
            while f + 1 < n:
                var next_c = frames[f + 1].left_foot_contact if side == 0 else frames[f + 1].right_foot_contact
                if not next_c or j_idx >= len(frames[f + 1].joint_positions):
                    break
                var p0 = frames[f].joint_positions[j_idx]
                var p1 = frames[f + 1].joint_positions[j_idx]
                var dx = p1.x - p0.x
                var dz = p1.z - p0.z
                travel += sqrt(dx * dx + dz * dz)
                f += 1
            if f - start >= 2:
                total_slide_m += travel
                spans += 1
            f += 1
    if spans == 0:
        return Float32(0.0)
    return (total_slide_m / Float32(spans)) * Float32(100.0)


def _gemx_camera_pose(m: GemxMotion, frame_idx: Int, width: Int, height: Int) -> MocapCameraPose:
    """Recover an approximate world-space camera pose from GEM-X world/in-camera translations."""
    var cam = MocapCameraPose()
    cam.aspect = Float32(width) / Float32(max(1, height))
    cam.fov_y_deg = 45.0
    var base = 3 * frame_idx
    if base + 2 < len(m.world_transl) and base + 2 < len(m.incam_transl):
        var wt = Vec3(m.world_transl[base], m.world_transl[base + 1] + Float32(0.95), m.world_transl[base + 2])
        var depth = max(Float32(1.5), abs(m.incam_transl[base + 2]))
        var lateral = -m.incam_transl[base]
        cam.pos = Vec3(wt.x + lateral, max(Float32(0.6), wt.y + Float32(0.45)), wt.z + depth)
        cam.forward = (wt - cam.pos).normalized()
        cam.up = Vec3(0.0, 1.0, 0.0)
    return cam


# ---------------------------------------------------------------- GEM-X bridge & export


def _run_gemx_image_sequence_impl(
    frames_rgb: List[GxFrame],
    width: Int,
    height: Int,
    fps: Float32,
    model_dir: String,
    track_box: MocapBBox,
    use_gpu: Bool,
    selected_track_id: Int,
) raises -> MocapTake:
    """Internal GEM-X ONNX image-sequence runner."""
    var actual_fps = fps if fps > Float32(0.0) else Float32(30.0)
    var gemx = Gemx.load(model_dir, gpu=use_gpu)
    var init_box = track_box
    if init_box.width() <= Float32(1.0) or init_box.height() <= Float32(1.0):
        init_box = MocapBBox(
            Float32(width) * Float32(0.22),
            Float32(height) * Float32(0.08),
            Float32(width) * Float32(0.78),
            Float32(height) * Float32(0.94),
            Float32(1.0),
        )
    var xyxy = gemx.track(frames_rgb, init_box.x0, init_box.y0, init_box.x1, init_box.y1)
    var motion = gemx.run(frames_rgb, xyxy)
    var skel = soma77_skeleton()
    var clip = gemx_clip(motion, skel, world=True, sample_rate=actual_fps)

    var take = MocapTake()
    take.name = "GEM-X Capture"
    take.backend_id = MOCAP_BACKEND_GEMX
    take.fps = actual_fps
    take.source_path = model_dir
    take.joint_names = skel.names.copy()
    take.parent_indices = skel.parents.copy()
    take.selected_track_id = selected_track_id if selected_track_id > 0 else 1

    var n_frames = clip.num_frames()
    var nj = skel.num_joints()
    var static_cols = len(motion.static_conf) // n_frames if n_frames > 0 else 0
    var dets_per_frame = List[List[MocapBBox]](capacity=n_frames)

    for f in range(n_frames):
        var world_xf = world_pose(skel, clip.frames[f], MbXform.identity())
        var mf = MocapFrame(f, Float32(f) / actual_fps)
        mf.root_pos = _mb_to_vec3(clip.frames[f][0].p)
        var conf_sum = Float32(0.0)
        for j in range(nj):
            mf.joint_positions.append(_mb_to_vec3(world_xf[j].p))
            mf.joint_rotations.append(_mb_to_quat(clip.frames[f][j].q))
            var kp_idx = (f * GX_JOINTS + j) * 3 + 2
            var c = motion.kp2d[kp_idx] if kp_idx < len(motion.kp2d) else Float32(0.9)
            c = min(Float32(1.0), max(Float32(0.0), c))
            mf.joint_confidences.append(c)
            conf_sum += c
        mf.mean_confidence = conf_sum / Float32(nj) if nj > 0 else Float32(0.0)
        if static_cols >= 4:
            var s0 = f * static_cols
            mf.left_foot_contact = motion.static_conf[s0] > Float32(0.0) or motion.static_conf[s0 + 1] > Float32(0.0)
            mf.right_foot_contact = motion.static_conf[s0 + 2] > Float32(0.0) or motion.static_conf[s0 + 3] > Float32(0.0)
        if static_cols >= 6:
            var s0 = f * static_cols
            mf.left_palm_contact = motion.static_conf[s0 + 4] > Float32(0.0)
            mf.right_palm_contact = motion.static_conf[s0 + 5] > Float32(0.0)
        mf.camera = _gemx_camera_pose(motion, f, width, height)
        var mean_c = mf.mean_confidence
        take.frames.append(mf^)

        var fd = List[MocapBBox](capacity=1)
        if 4 * f + 3 < len(xyxy):
            fd.append(MocapBBox(xyxy[4 * f], xyxy[4 * f + 1], xyxy[4 * f + 2], xyxy[4 * f + 3], mean_c))
        else:
            fd.append(MocapBBox(init_box.x0, init_box.y0, init_box.x1, init_box.y1, mean_c))
        dets_per_frame.append(fd^)

    var tracks = track_person_boxes(dets_per_frame, iou_threshold=Float32(0.15), max_missed_frames=8)
    take.selected_track_id = resolve_selected_track(tracks, selected_track_id)
    take.tracks = tracks^
    take.foot_slide_before_cm = _estimate_contact_foot_slide_cm(
        take.frames, SOMA77_LEFT_FOOT, SOMA77_RIGHT_FOOT
    )
    take.foot_slide_after_cm = take.foot_slide_before_cm
    return take^


def run_gemx_image_sequence(
    frames_rgb: List[GxFrame],
    width: Int,
    height: Int,
    fps: Float32,
    model_dir: String,
    track_box: MocapBBox = MocapBBox(),
    use_gpu: Bool = True,
    selected_track_id: Int = -1,
    allow_cpu_fallback: Bool = True,
) raises -> MocapTake:
    """Run real GEM-X ONNX inference over RGB frames and return a `MocapTake` on SOMA-77."""
    if len(frames_rgb) == 0:
        raise Error("rgbmocap: run_gemx_image_sequence received 0 frames")
    if use_gpu and allow_cpu_fallback:
        try:
            return _run_gemx_image_sequence_impl(
                frames_rgb, width, height, fps, model_dir, track_box, True, selected_track_id
            )
        except:
            return _run_gemx_image_sequence_impl(
                frames_rgb, width, height, fps, model_dir, track_box, False, selected_track_id
            )
    return _run_gemx_image_sequence_impl(
        frames_rgb, width, height, fps, model_dir, track_box, use_gpu, selected_track_id
    )


def mocap_take_to_mb_clip(take: MocapTake) -> MbClip:
    """Convert a `MocapTake` into a SOMA `MbClip` suitable for BVH or `NativeAnimation` export."""
    var skel: MbSkeleton
    var nj = take.num_joints()
    if nj == GX_JOINTS:
        skel = soma77_skeleton()
    else:
        skel = MbSkeleton()
        skel.names = take.joint_names.copy()
        skel.parents = take.parent_indices.copy()
        for j in range(nj):
            var x = MbXform.identity()
            if len(take.frames) > 0 and j < len(take.frames[0].joint_positions):
                var p = take.frames[0].joint_positions[j]
                var par = take.parent_indices[j] if j < len(take.parent_indices) else -1
                if par >= 0 and par < len(take.frames[0].joint_positions):
                    var pp = take.frames[0].joint_positions[par]
                    x.p = MbVec3(p.x - pp.x, p.y - pp.y, p.z - pp.z)
                else:
                    x.p = _vec3_to_mb(p)
            skel.reference.append(x)

    var clip = MbClip()
    clip.skeleton = skel.copy()
    clip.sample_rate = take.fps if take.fps > Float32(0.0) else Float32(30.0)
    var nf = len(take.frames)
    clip.left_foot_contacts = List[Bool](capacity=nf)
    clip.right_foot_contacts = List[Bool](capacity=nf)
    clip.left_hand_contacts = List[Bool](capacity=nf)
    clip.right_hand_contacts = List[Bool](capacity=nf)
    for f in range(nf):
        var pose = List[MbXform](capacity=nj)
        for j in range(nj):
            var x = skel.reference[j]
            if j == 0:
                x.p = _vec3_to_mb(take.frames[f].root_pos)
            if j < len(take.frames[f].joint_rotations):
                x.q = _quat_to_mb(take.frames[f].joint_rotations[j]).normalized()
            pose.append(x)
        clip.frames.append(pose^)
        clip.left_foot_contacts.append(take.frames[f].left_foot_contact)
        clip.right_foot_contacts.append(take.frames[f].right_foot_contact)
        clip.left_hand_contacts.append(take.frames[f].left_palm_contact)
        clip.right_hand_contacts.append(take.frames[f].right_palm_contact)
    return clip^


def export_mocap_take_bvh(take: MocapTake, out_path: String) raises:
    """Export `take` as a centimetre ZYX-Euler BVH file readable by Blender, Maya, and Flint."""
    if take.num_frames() == 0 or take.num_joints() == 0:
        raise Error("rgbmocap: cannot export empty MocapTake to BVH")
    var parent = parent_directory(out_path)
    if parent.byte_length() > 0:
        _ = make_dirs(parent)
    var clip = mocap_take_to_mb_clip(take)
    write_bvh(clip, out_path)


def mocap_take_to_native_animation(
    take: MocapTake,
    node_of_joint: List[Int] = List[Int](),
    name: String = "",
) -> NativeAnimation:
    """Convert `take` into a `NativeAnimation` for Flint's runtime animation & Scene retargeting."""
    var clip = mocap_take_to_mb_clip(take)
    var mapping = List[Int]()
    if len(node_of_joint) > 0:
        mapping = node_of_joint.copy()
    else:
        for j in range(clip.skeleton.num_joints()):
            mapping.append(j)
    var anim_name = name if name.byte_length() > 0 else (take.name if take.name.byte_length() > 0 else String("rgbmocap"))
    return clip_to_native_animation(clip, mapping, anim_name)


def mocap_take_to_native_model(take: MocapTake, name: String = "") -> NativeModel:
    """Builds a skeleton-only glTF 2.0 `NativeModel` carrying the full SOMA hierarchy and `NativeAnimation`."""
    var clip = mocap_take_to_mb_clip(take)
    var nj = clip.skeleton.num_joints()
    var model = NativeModel()
    model.nodes = List[NativeNode](capacity=nj)
    for j in range(nj):
        var nd = NativeNode()
        nd.name = clip.skeleton.names[j]
        var ref_xf = clip.skeleton.reference[j] if j < len(clip.skeleton.reference) else MbXform.identity()
        nd.translation = _mb_to_vec3(ref_xf.p)
        nd.rotation = _mb_to_quat(ref_xf.q).normalized()
        nd.scale = Vec3(Float32(1.0), Float32(1.0), Float32(1.0))
        nd.base_translation = nd.translation
        nd.base_rotation = nd.rotation
        nd.base_scale = nd.scale
        model.nodes.append(nd^)
    for j in range(nj):
        var par = clip.skeleton.parents[j] if j < len(clip.skeleton.parents) else -1
        if par >= 0 and par < nj:
            model.nodes[par].children.append(j)
        else:
            model.roots.append(j)
    var anim_name = name if name.byte_length() > 0 else (take.name if take.name.byte_length() > 0 else String("rgbmocap"))
    var mapping = List[Int](capacity=nj)
    for j in range(nj):
        mapping.append(j)
    var anim = clip_to_native_animation(clip, mapping, anim_name)
    model.animations.append(anim^)
    return model^


def export_mocap_take_glb(take: MocapTake, out_path: String) raises:
    """Exports `take` as a real glTF 2.0 binary `.glb` containing the SOMA skeleton hierarchy and animation channels."""
    if take.num_frames() == 0 or take.num_joints() == 0:
        raise Error("rgbmocap: cannot export empty MocapTake to GLB")
    var parent = parent_directory(out_path)
    if parent.byte_length() > 0 and parent != ".":
        _ = make_dirs(parent)
    var model = mocap_take_to_native_model(take)
    var glb_bytes = encode_native_glb(model)
    if len(glb_bytes) < 12:
        raise Error("rgbmocap: failed to encode glTF 2.0 GLB payload")
    if not write_file_durable(out_path, glb_bytes):
        raise Error("rgbmocap: cannot write GLB " + out_path)


# ---------------------------------------------------------------- synthetic demo take


def _soma_local_quat(orient: List[MbQuat], parents: List[Int], soma_idx: Int, delta_world: Quat) -> MbQuat:
    """Convert a T-pose-relative world delta rotation into SOMA-X's T-pose-oriented local frame."""
    var dq = _quat_to_mb(delta_world).normalized()
    if soma_idx == 1:
        return (dq * orient[1]).normalized()
    return (orient[parents[soma_idx]].inverse() * dq * orient[soma_idx]).normalized()


def _det_jitter(frame_idx: Int, channel: Int) -> Float32:
    """Deterministic zero-mean high-frequency tremor in [-1, 1] for One Euro Filter testing."""
    var a = Float32(frame_idx) * Float32(1.73) + Float32(channel) * Float32(2.41)
    var b = Float32(frame_idx) * Float32(2.89) + Float32(channel) * Float32(0.97)
    return Float32(0.6) * det_sin(a) + Float32(0.4) * det_cos(b)


def _clamp01(x: Float32) -> Float32:
    return min(Float32(1.0), max(Float32(0.0), x))


def generate_demo_mocap_take(num_frames: Int = 90, fps: Float32 = 30.0) -> MocapTake:
    """Generate a deterministic realistic 77-joint SOMA-X walking + turning + wave MocapTake.

    Includes:
      - Realistic micro-jitter on positions and rotations (for One Euro Filter verification)
      - Mild planted-foot slide (~6.5 cm) during stance phases (for Foot Contact Lock verification)
      - 2 tracked subjects (`Person #1` primary ~94% conf, `Person #2` background ~78% conf)
      - Per-frame confidence dips (emerald / amber / red heatbar coverage)
      - Smoothly moving 3D camera frustum tracking the subject
    """
    var n_frames = max(1, num_frames)
    var actual_fps = fps if fps > Float32(0.0) else Float32(30.0)
    var skel = soma77_skeleton()
    var parents78 = soma78_parents()
    var oq = soma78_t_pose_orient()
    var orient = List[MbQuat](capacity=78)
    for j in range(78):
        orient.append(MbQuat(oq[4 * j], oq[4 * j + 1], oq[4 * j + 2], oq[4 * j + 3]).normalized())

    var take = MocapTake()
    take.name = "Demo Walk & Wave (SOMA-77)"
    take.backend_id = MOCAP_BACKEND_GEMX
    take.fps = actual_fps
    take.source_path = "demo://walk_turn_wave_90f.mp4"
    take.joint_names = skel.names.copy()
    take.parent_indices = skel.parents.copy()
    take.selected_track_id = 1

    # Synthetic 2-person detections fed through the real greedy IoU tracker
    var dets_per_frame = List[List[MocapBBox]](capacity=n_frames)
    comptime TWO_PI: Float32 = 6.283185307179586

    for f in range(n_frames):
        var t = Float32(f) / actual_fps
        var u = Float32(f) / Float32(max(1, n_frames - 1))

        # Walking trajectory along -Z with gentle 35-deg right turn
        var yaw = Float32(0.61) * (u * u)  # 0 -> ~35 deg
        var dist = Float32(1.75) * u
        var root_x = Float32(0.32) * (u * u) + Float32(0.025) * det_sin(TWO_PI * t * Float32(0.85))
        var root_z = Float32(0.85) - dist
        var gait_phase = TWO_PI * t * Float32(0.85)  # ~0.85 full strides/sec -> ~0.58s stance
        var bob = Float32(0.028) * abs(det_sin(gait_phase))
        var jitter_x = Float32(0.008) * _det_jitter(f, 1)
        var jitter_y = Float32(0.006) * _det_jitter(f, 2)
        var jitter_z = Float32(0.008) * _det_jitter(f, 3)

        # Build local pose in SOMA-77 frame
        var nj = skel.num_joints()
        var local_xf = List[MbXform](capacity=nj)
        for j in range(nj):
            local_xf.append(skel.reference[j])

        var root_pos = Vec3(
            root_x + jitter_x,
            skel.reference[0].p.y - Float32(0.025) + bob + jitter_y,
            root_z + jitter_z,
        )
        local_xf[0].p = _vec3_to_mb(root_pos)

        # Root + spine + head rotations (with subtle jitter)
        var hip_roll = Float32(0.04) * det_sin(gait_phase) + Float32(0.015) * _det_jitter(f, 4)
        var hip_q = Quat.from_euler(Float32(0.03), yaw, hip_roll)
        local_xf[SOMA77_HIPS].q = _soma_local_quat(orient, parents78, SOMA77_HIPS + 1, hip_q)

        var spine_twist = Float32(-0.08) * det_sin(gait_phase)
        local_xf[SOMA77_SPINE1].q = _soma_local_quat(
            orient, parents78, SOMA77_SPINE1 + 1, Quat.from_euler(Float32(0.02), spine_twist * Float32(0.5), Float32(0.0))
        )
        local_xf[SOMA77_CHEST].q = _soma_local_quat(
            orient, parents78, SOMA77_CHEST + 1, Quat.from_euler(Float32(0.02), spine_twist, Float32(0.0))
        )
        var head_look = Float32(-0.18) * det_sin(u * Float32(3.14159265)) + Float32(0.02) * _det_jitter(f, 5)
        local_xf[SOMA77_HEAD].q = _soma_local_quat(
            orient, parents78, SOMA77_HEAD + 1, Quat.from_euler(Float32(-0.04), head_look, Float32(0.0))
        )

        # Legs: alternating walk gait (left swing when sin > 0, right swing when sin < 0)
        var l_swing = det_sin(gait_phase)
        var r_swing = -l_swing
        var l_hip_pitch = Float32(0.34) * l_swing + Float32(0.02) * _det_jitter(f, 6)
        var r_hip_pitch = Float32(0.34) * r_swing + Float32(0.02) * _det_jitter(f, 7)
        var l_knee_bend = Float32(0.08) + Float32(0.52) * max(Float32(0.0), l_swing)
        var r_knee_bend = Float32(0.08) + Float32(0.52) * max(Float32(0.0), r_swing)
        var l_ankle_pitch = Float32(-0.15) * l_swing
        var r_ankle_pitch = Float32(-0.15) * r_swing

        local_xf[SOMA77_LEFT_LEG].q = _soma_local_quat(
            orient, parents78, SOMA77_LEFT_LEG + 1, Quat.from_euler(l_hip_pitch, Float32(0.0), Float32(0.0))
        )
        local_xf[SOMA77_LEFT_SHIN].q = _soma_local_quat(
            orient, parents78, SOMA77_LEFT_SHIN + 1, Quat.from_euler(-l_knee_bend, Float32(0.0), Float32(0.0))
        )
        local_xf[SOMA77_LEFT_FOOT].q = _soma_local_quat(
            orient, parents78, SOMA77_LEFT_FOOT + 1, Quat.from_euler(l_ankle_pitch, Float32(0.0), Float32(0.0))
        )
        local_xf[SOMA77_RIGHT_LEG].q = _soma_local_quat(
            orient, parents78, SOMA77_RIGHT_LEG + 1, Quat.from_euler(r_hip_pitch, Float32(0.0), Float32(0.0))
        )
        local_xf[SOMA77_RIGHT_SHIN].q = _soma_local_quat(
            orient, parents78, SOMA77_RIGHT_SHIN + 1, Quat.from_euler(-r_knee_bend, Float32(0.0), Float32(0.0))
        )
        local_xf[SOMA77_RIGHT_FOOT].q = _soma_local_quat(
            orient, parents78, SOMA77_RIGHT_FOOT + 1, Quat.from_euler(r_ankle_pitch, Float32(0.0), Float32(0.0))
        )

        # Left arm counter-swing (lowered from T-pose ~68 deg)
        var l_arm_pitch = Float32(-0.26) * l_swing + Float32(0.02) * _det_jitter(f, 8)
        local_xf[SOMA77_LEFT_ARM].q = _soma_local_quat(
            orient, parents78, SOMA77_LEFT_ARM + 1, Quat.from_euler(l_arm_pitch, Float32(0.0), Float32(-1.18))
        )
        local_xf[SOMA77_LEFT_FOREARM].q = _soma_local_quat(
            orient, parents78, SOMA77_LEFT_FOREARM + 1, Quat.from_euler(Float32(0.28), Float32(0.0), Float32(0.0))
        )

        # Right arm: natural swing, then raises into a wave during u in [0.35, 0.85]
        var wave_env = Float32(0.0)
        if u > Float32(0.32) and u < Float32(0.88):
            var wu = (u - Float32(0.32)) / Float32(0.56)
            wave_env = det_sin(wu * Float32(3.14159265))
        var r_arm_roll = Float32(1.18) * (Float32(1.0) - wave_env) + Float32(-0.55) * wave_env
        var r_arm_pitch = Float32(-0.26) * r_swing * (Float32(1.0) - wave_env) + Float32(0.35) * wave_env
        var r_forearm_wave = Float32(0.28) + wave_env * (Float32(0.95) + Float32(0.35) * det_sin(TWO_PI * t * Float32(2.6)))
        local_xf[SOMA77_RIGHT_ARM].q = _soma_local_quat(
            orient, parents78, SOMA77_RIGHT_ARM + 1, Quat.from_euler(r_arm_pitch, Float32(0.0), r_arm_roll)
        )
        local_xf[SOMA77_RIGHT_FOREARM].q = _soma_local_quat(
            orient, parents78, SOMA77_RIGHT_FOREARM + 1, Quat.from_euler(r_forearm_wave, Float32(0.0), Float32(0.0))
        )

        # Forward kinematics on SOMA-77
        var world_xf = world_pose(skel, local_xf, MbXform.identity())

        # Contact flags & realistic planted-foot stance with ~6.5 cm intentional slide
        # Stance is strictly sin(phase) <= -0.05 (phase mod 2pi in [pi+0.05, 2pi-0.05]),
        # so stride step index transitions cleanly at mid-swing (never mid-stance).
        var l_contact = l_swing <= Float32(-0.05)
        var r_contact = r_swing <= Float32(-0.05)
        var cycles_l = gait_phase / TWO_PI
        var l_step_idx = Int(cycles_l)
        var l_cycle_frac = cycles_l - Float32(l_step_idx)  # [0, 1); stance is [0.5, 1.0)
        var l_stance_u = _clamp01((l_cycle_frac - Float32(0.5)) * Float32(2.0))

        var cycles_r = (gait_phase + Float32(3.14159265)) / TWO_PI
        var r_step_idx = Int(cycles_r)
        var r_cycle_frac = cycles_r - Float32(r_step_idx)
        var r_stance_u = _clamp01((r_cycle_frac - Float32(0.5)) * Float32(2.0))

        var mf = MocapFrame(f, t)
        mf.root_pos = root_pos
        mf.left_foot_contact = l_contact
        mf.right_foot_contact = r_contact
        mf.left_palm_contact = False
        mf.right_palm_contact = False

        # Per-frame confidence curve with realistic occlusion dips at ~33% and ~73%
        var dip1 = max(Float32(0.0), Float32(1.0) - abs(u - Float32(0.34)) / Float32(0.07))
        var dip2 = max(Float32(0.0), Float32(1.0) - abs(u - Float32(0.73)) / Float32(0.06))
        var frame_base_conf = Float32(0.94) - Float32(0.30) * dip1 - Float32(0.45) * dip2

        var conf_sum = Float32(0.0)
        for j in range(nj):
            var p = _mb_to_vec3(world_xf[j].p)
            # Subtle per-joint micro-jitter (~6 mm)
            var jx = Float32(0.006) * _det_jitter(f, j * 3 + 11)
            var jy = Float32(0.005) * _det_jitter(f, j * 3 + 12)
            var jz = Float32(0.006) * _det_jitter(f, j * 3 + 13)
            p = Vec3(p.x + jx, max(Float32(0.015), p.y + jy), p.z + jz)

            # Shape left/right foot & toe trajectories so stance feet sit near ground with ~6.5 cm slide
            if j == SOMA77_LEFT_FOOT or j == SOMA77_LEFT_TOE_BASE:
                var step_u = min(Float32(1.0), (Float32(l_step_idx) + Float32(0.75)) / Float32(2.6))
                var anchor_z = Float32(0.85) - Float32(1.75) * step_u
                var anchor_x = Float32(0.11) + Float32(0.32) * (step_u * step_u)
                if l_contact:
                    var slide_z = Float32(-0.068) * l_stance_u
                    var slide_x = Float32(0.016) * l_stance_u
                    var toe_off = Float32(-0.12) if j == SOMA77_LEFT_TOE_BASE else Float32(0.0)
                    var foot_y = Float32(0.022) if j == SOMA77_LEFT_TOE_BASE else Float32(0.048)
                    p = Vec3(
                        anchor_x + slide_x + jx * Float32(0.12),
                        foot_y + abs(jy) * Float32(0.25),
                        anchor_z + slide_z + toe_off + jz * Float32(0.12),
                    )
                else:
                    var lift = Float32(0.14) * max(Float32(0.0), l_swing)
                    p = Vec3(p.x, Float32(0.06) + lift, p.z)
            elif j == SOMA77_RIGHT_FOOT or j == SOMA77_RIGHT_TOE_BASE:
                var step_u = min(Float32(1.0), (Float32(r_step_idx) + Float32(0.25)) / Float32(2.6))
                var anchor_z = Float32(0.85) - Float32(1.75) * step_u
                var anchor_x = Float32(-0.11) + Float32(0.32) * (step_u * step_u)
                if r_contact:
                    var slide_z = Float32(-0.068) * r_stance_u
                    var slide_x = Float32(-0.016) * r_stance_u
                    var toe_off = Float32(-0.12) if j == SOMA77_RIGHT_TOE_BASE else Float32(0.0)
                    var foot_y = Float32(0.022) if j == SOMA77_RIGHT_TOE_BASE else Float32(0.048)
                    p = Vec3(
                        anchor_x + slide_x + jx * Float32(0.12),
                        foot_y + abs(jy) * Float32(0.25),
                        anchor_z + slide_z + toe_off + jz * Float32(0.12),
                    )
                else:
                    var lift = Float32(0.14) * max(Float32(0.0), r_swing)
                    p = Vec3(p.x, Float32(0.06) + lift, p.z)

            mf.joint_positions.append(p)
            mf.joint_rotations.append(_mb_to_quat(local_xf[j].q))
            var j_conf = _clamp01(frame_base_conf + Float32(0.04) * _det_jitter(f, j + 50))
            mf.joint_confidences.append(j_conf)
            conf_sum += j_conf

        mf.mean_confidence = conf_sum / Float32(nj) if nj > 0 else Float32(0.0)

        # Moving camera frustum tracking the walker
        var cam_angle = Float32(-0.22) + Float32(0.48) * u
        var cam_pos = Vec3(
            root_pos.x + Float32(3.1) * det_sin(cam_angle),
            Float32(1.52) + Float32(0.08) * det_sin(u * Float32(3.14159265)),
            root_pos.z + Float32(3.1) * det_cos(cam_angle),
        )
        var look_target = Vec3(root_pos.x, Float32(1.02), root_pos.z)
        mf.camera = MocapCameraPose(
            cam_pos,
            (look_target - cam_pos).normalized(),
            Vec3(0.0, 1.0, 0.0),
            Float32(45.0),
            Float32(16.0) / Float32(9.0),
        )
        take.frames.append(mf^)

        # Frame detections for 2-person tracking (1280x720 virtual video frame)
        var f_dets = List[MocapBBox](capacity=2)
        var p1_cx = Float32(560.0) + Float32(140.0) * u
        var p1_conf = _clamp01(Float32(0.95) - Float32(0.04) * dip1)
        f_dets.append(MocapBBox(p1_cx - Float32(115.0), Float32(120.0), p1_cx + Float32(115.0), Float32(640.0), p1_conf))

        var bg_start = n_frames // 6
        var bg_end = (n_frames * 5) // 6
        if f >= bg_start and f <= bg_end:
            var bu = Float32(f - bg_start) / Float32(max(1, bg_end - bg_start))
            var p2_cx = Float32(1040.0) - Float32(160.0) * bu
            var p2_conf = _clamp01(Float32(0.78) + Float32(0.05) * det_sin(bu * TWO_PI))
            f_dets.append(MocapBBox(p2_cx - Float32(68.0), Float32(210.0), p2_cx + Float32(68.0), Float32(560.0), p2_conf))
        dets_per_frame.append(f_dets^)

    take.tracks = track_person_boxes(dets_per_frame, iou_threshold=Float32(0.30), max_missed_frames=8)
    take.foot_slide_before_cm = _estimate_contact_foot_slide_cm(
        take.frames, SOMA77_LEFT_FOOT, SOMA77_RIGHT_FOOT
    )
    take.foot_slide_after_cm = take.foot_slide_before_cm
    return take^


# ---------------------------------------------------------------- Pure-Mojo RTMPose + MotionBERT ONNX Runner


def find_rtmpose_mbert_model_dir(cache_root: String = "") -> String:
    """Returns the first directory holding both `rtmpose_body.onnx` and `motionbert_dstformer.onnx`, or ""."""
    var env_cache = env_value("FLINT_MODEL_CACHE")
    var home = env_value("HOME")
    var files: List[String] = ["rtmpose_body.onnx", "motionbert_dstformer.onnx"]
    var dirs = List[String]()
    if cache_root.byte_length() > 0:
        dirs.append(_join_path(cache_root, "rtmpose_mbert"))
        dirs.append(cache_root)
    else:
        if env_cache.byte_length() > 0:
            dirs.append(_join_path(env_cache, "rtmpose_mbert"))
        if home.byte_length() > 0:
            dirs.append(_join_path(home, ".cache/flint/models/rtmpose_mbert"))
    for i in range(len(dirs)):
        if _count_present_files(dirs[i], files) == len(files):
            return dirs[i]
    return String()


def decode_simcc_keypoints_17(
    simcc_x: List[Float32],
    simcc_y: List[Float32],
    bins_x: Int,
    bins_y: Int,
    box: MocapBBox,
    simcc_split_ratio: Float32 = Float32(2.0),
) -> List[Float32]:
    """Decodes RTMPose SimCC 1D logits `[17, bins_x]` & `[17, bins_y]` into `[17 * 3]` `(x, y, conf)`
    in image pixel coordinates mapped onto `box`."""
    var out = List[Float32](length=17 * 3, fill=Float32(0.0))
    if bins_x <= 0 or bins_y <= 0 or len(simcc_x) < 17 * bins_x or len(simcc_y) < 17 * bins_y:
        return out^
    var inv_w = Float32(1.0) / max(Float32(1.0), Float32(bins_x) / max(Float32(0.5), simcc_split_ratio))
    var inv_h = Float32(1.0) / max(Float32(1.0), Float32(bins_y) / max(Float32(0.5), simcc_split_ratio))
    var bw = max(Float32(1.0), box.width())
    var bh = max(Float32(1.0), box.height())
    for j in range(17):
        var bx_best = 0
        var vx_best = simcc_x[j * bins_x]
        for bx in range(1, bins_x):
            var v = simcc_x[j * bins_x + bx]
            if v > vx_best:
                vx_best = v
                bx_best = bx
        var by_best = 0
        var vy_best = simcc_y[j * bins_y]
        for by in range(1, bins_y):
            var v = simcc_y[j * bins_y + by]
            if v > vy_best:
                vy_best = v
                by_best = by
        var u = (Float32(bx_best) / max(Float32(0.5), simcc_split_ratio)) * inv_w
        var v = (Float32(by_best) / max(Float32(0.5), simcc_split_ratio)) * inv_h
        out[j * 3 + 0] = box.x0 + u * bw
        out[j * 3 + 1] = box.y0 + v * bh
        out[j * 3 + 2] = _clamp01(min(vx_best, vy_best))
    return out^


def _quat_from_two_dirs(from_d: Vec3, to_d: Vec3) -> Quat:
    """Shortest-arc unit quaternion rotating unit vector `from_d` onto `to_d`."""
    var a = from_d.normalized()
    var b = to_d.normalized()
    var d = a.dot(b)
    if d >= Float32(0.999999):
        return Quat.identity()
    if d <= Float32(-0.999999):
        var ortho = Vec3(Float32(1.0), Float32(0.0), Float32(0.0)) if abs(a.x) < Float32(0.9) else Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
        var ax = a.cross(ortho).normalized()
        return Quat(ax.x, ax.y, ax.z, Float32(0.0))
    var c = a.cross(b)
    var q = Quat(c.x, c.y, c.z, Float32(1.0) + d)
    return q.normalized()


def _quat_from_basis_vecs(rx: Vec3, ry: Vec3, rz: Vec3) -> Quat:
    """Converts a right-handed orthonormal 3x3 basis `(rx, ry, rz)` into a unit `Quat`."""
    var m00 = rx.x; var m01 = ry.x; var m02 = rz.x
    var m10 = rx.y; var m11 = ry.y; var m12 = rz.y
    var m20 = rx.z; var m21 = ry.z; var m22 = rz.z
    var tr = m00 + m11 + m22
    var q: Quat
    if tr > Float32(0.0):
        var s = sqrt(tr + Float32(1.0)) * Float32(2.0)
        var inv_s = Float32(1.0) / max(Float32(1.0e-7), s)
        q = Quat((m21 - m12) * inv_s, (m02 - m20) * inv_s, (m10 - m01) * inv_s, Float32(0.25) * s)
    elif m00 > m11 and m00 > m22:
        var s = sqrt(max(Float32(1.0e-7), Float32(1.0) + m00 - m11 - m22)) * Float32(2.0)
        var inv_s = Float32(1.0) / max(Float32(1.0e-7), s)
        q = Quat(Float32(0.25) * s, (m01 + m10) * inv_s, (m02 + m20) * inv_s, (m21 - m12) * inv_s)
    elif m11 > m22:
        var s = sqrt(max(Float32(1.0e-7), Float32(1.0) + m11 - m00 - m22)) * Float32(2.0)
        var inv_s = Float32(1.0) / max(Float32(1.0e-7), s)
        q = Quat((m01 + m10) * inv_s, Float32(0.25) * s, (m12 + m21) * inv_s, (m02 - m20) * inv_s)
    else:
        var s = sqrt(max(Float32(1.0e-7), Float32(1.0) + m22 - m00 - m11)) * Float32(2.0)
        var inv_s = Float32(1.0) / max(Float32(1.0e-7), s)
        q = Quat((m02 + m20) * inv_s, (m12 + m21) * inv_s, Float32(0.25) * s, (m10 - m01) * inv_s)
    return q.normalized()


def _orthonormal_frame_quat(up_raw: Vec3, lateral_raw: Vec3) -> Quat:
    """Constructs a right-handed basis quaternion with `+Y = up_raw`, `+X ~= lateral_raw`."""
    var y = up_raw.normalized() if up_raw.length_squared() > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
    var lat = lateral_raw - y * lateral_raw.dot(y)
    var x = lat.normalized() if lat.length_squared() > Float32(1.0e-8) else (
        Vec3(1.0, 0.0, 0.0) if abs(y.x) < Float32(0.9) else Vec3(0.0, 0.0, 1.0)
    )
    var z = x.cross(y).normalized()
    x = y.cross(z).normalized()
    return _quat_from_basis_vecs(x, y, z)


def solve_soma77_orientations_from_positions(mut mf: MocapFrame):
    """Solves anatomical local SOMA-77 joint orientations (`mf.joint_rotations`) from 3D world
    joint positions (`mf.joint_positions`) using torso orthonormal frames + parent-to-child
    bone-direction swing/twist alignment."""
    var skel = soma77_skeleton()
    var nj = skel.num_joints()
    if len(mf.joint_positions) < nj or len(mf.joint_rotations) < nj:
        return
    var rest_w = world_pose(skel, skel.reference, MbXform.identity())
    var rest_pos = List[Vec3](capacity=nj)
    var rest_rot = List[Quat](capacity=nj)
    for j in range(nj):
        rest_pos.append(_mb_to_vec3(rest_w[j].p))
        rest_rot.append(_mb_to_quat(rest_w[j].q).normalized())

    # Primary child bone for each major SOMA-77 articulated joint
    var primary_child = List[Int](length=nj, fill=-1)
    primary_child[SOMA77_HIPS] = SOMA77_SPINE1
    primary_child[SOMA77_SPINE1] = SOMA77_SPINE2
    primary_child[SOMA77_SPINE2] = SOMA77_CHEST
    primary_child[SOMA77_CHEST] = SOMA77_NECK1
    primary_child[SOMA77_NECK1] = SOMA77_NECK2
    primary_child[SOMA77_NECK2] = SOMA77_HEAD
    primary_child[SOMA77_LEFT_SHOULDER] = SOMA77_LEFT_ARM
    primary_child[SOMA77_LEFT_ARM] = SOMA77_LEFT_FOREARM
    primary_child[SOMA77_LEFT_FOREARM] = SOMA77_LEFT_HAND
    primary_child[SOMA77_RIGHT_SHOULDER] = SOMA77_RIGHT_ARM
    primary_child[SOMA77_RIGHT_ARM] = SOMA77_RIGHT_FOREARM
    primary_child[SOMA77_RIGHT_FOREARM] = SOMA77_RIGHT_HAND
    primary_child[SOMA77_LEFT_LEG] = SOMA77_LEFT_SHIN
    primary_child[SOMA77_LEFT_SHIN] = SOMA77_LEFT_FOOT
    primary_child[SOMA77_LEFT_FOOT] = SOMA77_LEFT_TOE_BASE
    primary_child[SOMA77_RIGHT_LEG] = SOMA77_RIGHT_SHIN
    primary_child[SOMA77_RIGHT_SHIN] = SOMA77_RIGHT_FOOT
    primary_child[SOMA77_RIGHT_FOOT] = SOMA77_RIGHT_TOE_BASE

    # Reference torso frames in SOMA-77 rest pose
    var rest_hips_frame = _orthonormal_frame_quat(
        rest_pos[SOMA77_SPINE1] - rest_pos[SOMA77_HIPS],
        rest_pos[SOMA77_LEFT_LEG] - rest_pos[SOMA77_RIGHT_LEG],
    )
    var rest_chest_frame = _orthonormal_frame_quat(
        rest_pos[SOMA77_NECK1] - rest_pos[SOMA77_CHEST],
        rest_pos[SOMA77_LEFT_ARM] - rest_pos[SOMA77_RIGHT_ARM],
    )

    var world_delta = List[Quat](length=nj, fill=Quat.identity())
    var solved_world = List[Quat](length=nj, fill=Quat.identity())
    for j in range(nj):
        var par = skel.parents[j]
        var par_delta = world_delta[par] if (par >= 0 and par < j) else Quat.identity()
        var j_delta = par_delta

        if j == SOMA77_HIPS:
            var obs_hips_frame = _orthonormal_frame_quat(
                mf.joint_positions[SOMA77_SPINE1] - mf.joint_positions[SOMA77_HIPS],
                mf.joint_positions[SOMA77_LEFT_LEG] - mf.joint_positions[SOMA77_RIGHT_LEG],
            )
            j_delta = (obs_hips_frame * rest_hips_frame.conjugate()).normalized()
        elif j == SOMA77_CHEST:
            var obs_chest_frame = _orthonormal_frame_quat(
                mf.joint_positions[SOMA77_NECK1] - mf.joint_positions[SOMA77_CHEST],
                mf.joint_positions[SOMA77_LEFT_ARM] - mf.joint_positions[SOMA77_RIGHT_ARM],
            )
            j_delta = (obs_chest_frame * rest_chest_frame.conjugate()).normalized()
        else:
            var c = primary_child[j]
            if c >= 0 and c < nj:
                var rest_dir = rest_pos[c] - rest_pos[j]
                var obs_dir = mf.joint_positions[c] - mf.joint_positions[j]
                if rest_dir.length_squared() > Float32(1.0e-6) and obs_dir.length_squared() > Float32(1.0e-6):
                    var pred_dir = par_delta.rotate(rest_dir.normalized())
                    var swing = _quat_from_two_dirs(pred_dir, obs_dir.normalized())
                    j_delta = (swing * par_delta).normalized()

        world_delta[j] = j_delta
        solved_world[j] = (j_delta * rest_rot[j]).normalized()
        if par >= 0 and par < j:
            mf.joint_rotations[j] = (solved_world[par].conjugate() * solved_world[j]).normalized()
        else:
            mf.joint_rotations[j] = solved_world[j]


def lift_coco17_3d_to_soma77_frame(
    kpts3d_17: List[Vec3],
    kpts_conf_17: List[Float32],
    frame_idx: Int,
    timestamp: Float32,
    foot_contact_y_thresh: Float32 = Float32(0.08),
) -> MocapFrame:
    """Maps a 17-joint Human3.6M/COCO-17 3D skeleton (Y-up metres) onto a 77-joint SOMA-77
    `MocapFrame` with solved parent-to-child joint orientations."""
    var skel = soma77_skeleton()
    var nj = skel.num_joints()
    var mf = MocapFrame(frame_idx, timestamp)
    var rest_w = world_pose(skel, skel.reference, MbXform.identity())
    for j in range(nj):
        mf.joint_positions.append(_mb_to_vec3(rest_w[j].p))
        mf.joint_rotations.append(_mb_to_quat(skel.reference[j].q).normalized())
        mf.joint_confidences.append(Float32(0.85))
    if len(kpts3d_17) < 17:
        return mf^

    # H36M-17 / COCO-17 canonical mapping:
    # 0=Hips, 1=R_Hip, 2=R_Knee, 3=R_Ankle, 4=L_Hip, 5=L_Knee, 6=L_Ankle,
    # 7=Spine, 8=Thorax/Chest, 9=Neck, 10=Head, 11=L_Shoulder, 12=L_Elbow, 13=L_Wrist,
    # 14=R_Shoulder, 15=R_Elbow, 16=R_Wrist
    var root_p = kpts3d_17[0]
    var root_delta = root_p - mf.joint_positions[SOMA77_HIPS]
    for j in range(nj):
        mf.joint_positions[j] = mf.joint_positions[j] + root_delta

    var soma_map: List[Int] = [
        SOMA77_HIPS,
        SOMA77_RIGHT_LEG,
        SOMA77_RIGHT_SHIN,
        SOMA77_RIGHT_FOOT,
        SOMA77_LEFT_LEG,
        SOMA77_LEFT_SHIN,
        SOMA77_LEFT_FOOT,
        SOMA77_SPINE1,
        SOMA77_CHEST,
        SOMA77_NECK1,
        SOMA77_HEAD,
        SOMA77_LEFT_ARM,
        SOMA77_LEFT_FOREARM,
        SOMA77_LEFT_HAND,
        SOMA77_RIGHT_ARM,
        SOMA77_RIGHT_FOREARM,
        SOMA77_RIGHT_HAND,
    ]
    var conf_sum = Float32(0.0)
    for k in range(17):
        var sj = soma_map[k]
        mf.joint_positions[sj] = kpts3d_17[k]
        var c = _clamp01(kpts_conf_17[k]) if k < len(kpts_conf_17) else Float32(0.9)
        mf.joint_confidences[sj] = c
        conf_sum += c

    # Interpolate Spine2, Neck2, Shoulders & ToeBases from mapped 17 keypoints
    mf.joint_positions[SOMA77_SPINE2] = (kpts3d_17[7] + kpts3d_17[8]) * Float32(0.5)
    mf.joint_positions[SOMA77_NECK2] = (kpts3d_17[9] + kpts3d_17[10]) * Float32(0.5)
    mf.joint_positions[SOMA77_LEFT_SHOULDER] = (kpts3d_17[8] + kpts3d_17[11]) * Float32(0.5)
    mf.joint_positions[SOMA77_RIGHT_SHOULDER] = (kpts3d_17[8] + kpts3d_17[14]) * Float32(0.5)
    # Orient toe tips along body forward derived from hip lateral axis
    var hip_lat = kpts3d_17[4] - kpts3d_17[1]
    var body_fwd = Vec3(Float32(0.0), Float32(1.0), Float32(0.0)).cross(hip_lat)
    body_fwd = body_fwd.normalized() if body_fwd.length_squared() > Float32(1.0e-6) else Vec3(0.0, 0.0, 1.0)
    mf.joint_positions[SOMA77_LEFT_TOE_BASE] = kpts3d_17[6] + Vec3(body_fwd.x * Float32(0.12), Float32(-0.02), body_fwd.z * Float32(0.12))
    mf.joint_positions[SOMA77_RIGHT_TOE_BASE] = kpts3d_17[3] + Vec3(body_fwd.x * Float32(0.12), Float32(-0.02), body_fwd.z * Float32(0.12))

    # Solve 3D-keypoint-to-SOMA-77 local joint orientations
    solve_soma77_orientations_from_positions(mf)

    mf.root_pos = root_p
    mf.mean_confidence = conf_sum / Float32(17.0)
    mf.left_foot_contact = kpts3d_17[6].y <= foot_contact_y_thresh
    mf.right_foot_contact = kpts3d_17[3].y <= foot_contact_y_thresh
    return mf^


def _pad_bbox_to_aspect(
    box: MocapBBox,
    aspect_w_over_h: Float32 = Float32(192.0) / Float32(256.0),
    pad_scale: Float32 = Float32(1.25),
) -> MocapBBox:
    """Expands `box` symmetrically around its center with `pad_scale` margin while enforcing
    exact `aspect_w_over_h` (3:4 for RTMPose 192x256) so person crops never squash or stretch."""
    var aspect = max(Float32(0.1), aspect_w_over_h)
    var margin = max(Float32(1.0), pad_scale)
    var cx = (box.x0 + box.x1) * Float32(0.5)
    var cy = (box.y0 + box.y1) * Float32(0.5)
    var bw = max(Float32(1.0), box.width()) * margin
    var bh = max(Float32(1.0), box.height()) * margin
    if bw > bh * aspect:
        bh = bw / aspect
    else:
        bw = bh * aspect
    return MocapBBox(
        cx - bw * Float32(0.5),
        cy - bh * Float32(0.5),
        cx + bw * Float32(0.5),
        cy + bh * Float32(0.5),
        box.confidence,
    )


def plan_mocap_temporal_chunks(
    num_frames: Int,
    clip_window: Int = 243,
    overlap: Int = 81,
) -> List[Tuple[Int, Int]]:
    """Plans overlapping `(start_frame, valid_len)` windows of length `clip_window` (243 for
    MotionBERT DSTFormer) covering `[0, num_frames)` with edge-padding for short/tail clips."""
    var chunks = List[Tuple[Int, Int]]()
    if num_frames <= 0:
        return chunks^
    var win = max(1, clip_window)
    if num_frames <= win:
        chunks.append((0, num_frames))
        return chunks^
    var ov = max(0, min(win - 1, overlap))
    var stride = max(1, win - ov)
    var start = 0
    while start < num_frames:
        var valid = min(win, num_frames - start)
        chunks.append((start, valid))
        if start + win >= num_frames:
            break
        start += stride
        if start + win > num_frames and num_frames > win:
            # Align final chunk cleanly onto the tail [num_frames - win, num_frames)
            var tail_start = num_frames - win
            if tail_start > chunks[len(chunks) - 1][0]:
                chunks.append((tail_start, win))
            break
    return chunks^


struct RtmPoseMotionBertRunner(Movable):
    """Pure-Mojo ONNX inference runner for `rtmpose_body.onnx` (SimCC 2D pose) +
    `motionbert_dstformer.onnx` (DSTFormer temporal 2D->3D lifting)."""

    var rtmpose: OnnxModel
    var motionbert: OnnxModel
    var input_w: Int
    var input_h: Int
    var clip_window: Int

    def __init__(out self, model_dir: String, gpu: Bool = True) raises:
        var rtm_path = _join_path(model_dir, "rtmpose_body.onnx")
        var mbert_path = _join_path(model_dir, "motionbert_dstformer.onnx")
        if file_size(rtm_path) <= 0:
            raise Error("rgbmocap: missing rtmpose_body.onnx in " + model_dir)
        if file_size(mbert_path) <= 0:
            raise Error("rgbmocap: missing motionbert_dstformer.onnx in " + model_dir)
        self.rtmpose = OnnxModel.load(rtm_path)
        self.motionbert = OnnxModel.load(mbert_path)
        if gpu:
            _ = self.rtmpose.use_gpu()
            _ = self.motionbert.use_gpu()
        self.input_w = 192
        self.input_h = 256
        self.clip_window = 243

    def detect_2d_frame(mut self, frame: GxFrame, box: MocapBBox) raises -> List[Float32]:
        """Runs `rtmpose_body.onnx` on a 3:4 aspect-preserving padded RGB crop and returns `[17*3]` `(x,y,conf)`."""
        var ih = self.input_h
        var iw = self.input_w
        var aspect = Float32(iw) / Float32(max(1, ih))
        var crop_box = _pad_bbox_to_aspect(box, aspect)
        var inp = Tensor.zeros([1, 3, ih, iw])
        var bw = max(Float32(1.0), crop_box.width())
        var bh = max(Float32(1.0), crop_box.height())
        # ImageNet mean/std normalization
        var mean_r = Float32(123.675); var mean_g = Float32(116.28); var mean_b = Float32(103.53)
        var inv_r = Float32(1.0 / 58.395); var inv_g = Float32(1.0 / 57.12); var inv_b = Float32(1.0 / 57.375)
        var fw = max(1, frame.width)
        var fh = max(1, frame.height)
        for py in range(ih):
            var sy_f = crop_box.y0 + (Float32(py) + Float32(0.5)) / Float32(ih) * bh
            var sy = Int(sy_f)
            var in_y = sy >= 0 and sy < fh
            for px in range(iw):
                var sx_f = crop_box.x0 + (Float32(px) + Float32(0.5)) / Float32(iw) * bw
                var sx = Int(sx_f)
                var r = Float32(0.0); var g = Float32(0.0); var b = Float32(0.0)
                if in_y and sx >= 0 and sx < fw:
                    var base = (sy * fw + sx) * 3
                    if base + 2 < len(frame.rgb):
                        r = Float32(frame.rgb[base + 0])
                        g = Float32(frame.rgb[base + 1])
                        b = Float32(frame.rgb[base + 2])
                inp.f[0 * ih * iw + py * iw + px] = (r - mean_r) * inv_r
                inp.f[1 * ih * iw + py * iw + px] = (g - mean_g) * inv_g
                inp.f[2 * ih * iw + py * iw + px] = (b - mean_b) * inv_b
        var in_names = self.rtmpose.input_names()
        var in_name = in_names[0] if len(in_names) > 0 else String("input")
        self.rtmpose.set_input(in_name, inp^)
        self.rtmpose.run()
        var out_names = self.rtmpose.output_names()
        if len(out_names) < 2:
            raise Error("rgbmocap: rtmpose_body.onnx expected 2 SimCC outputs (simcc_x, simcc_y)")
        var ox = self.rtmpose.output(out_names[0])
        var oy = self.rtmpose.output(out_names[1])
        var bx = ox.shape[len(ox.shape) - 1] if len(ox.shape) > 0 else iw * 2
        var by = oy.shape[len(oy.shape) - 1] if len(oy.shape) > 0 else ih * 2
        return decode_simcc_keypoints_17(ox.f, oy.f, bx, by, crop_box)

    def lift_2d_sequence_to_3d(
        mut self,
        kpts2d_seq: List[List[Float32]],
        width: Int,
        height: Int,
    ) raises -> List[List[Vec3]]:
        """Runs `motionbert_dstformer.onnx` using fixed-length (`self.clip_window = 243`) edge-padded
        overlapping temporal windows with smooth triangular overlap blending -> `[T][17]` 3D joints."""
        var nf = len(kpts2d_seq)
        var out = List[List[Vec3]](capacity=nf)
        if nf == 0:
            return out^
        var win = max(1, self.clip_window)
        var overlap = win // 3 if win >= 3 else 0
        var chunks = plan_mocap_temporal_chunks(nf, win, overlap)
        var scale_xy = Float32(max(1, max(width, height))) * Float32(0.5)
        var cx = Float32(width) * Float32(0.5)
        var cy = Float32(height) * Float32(0.5)

        var acc_pts = List[Vec3](length=nf * 17, fill=Vec3())
        var acc_w = List[Float32](length=nf, fill=Float32(0.0))
        var in_names = self.motionbert.input_names()
        var in_name = in_names[0] if len(in_names) > 0 else String("input")
        var half_win = Float32(win) * Float32(0.5)

        for ci in range(len(chunks)):
            var c_start = chunks[ci][0]
            var c_valid = chunks[ci][1]
            var inp = Tensor.zeros([1, win, 17, 3])
            for t in range(win):
                var src_f = max(0, min(nf - 1, c_start + t))
                ref kp = kpts2d_seq[src_f]
                for j in range(17):
                    var x = (kp[j * 3 + 0] - cx) / scale_xy if j * 3 + 2 < len(kp) else Float32(0.0)
                    var y = (kp[j * 3 + 1] - cy) / scale_xy if j * 3 + 2 < len(kp) else Float32(0.0)
                    var c = kp[j * 3 + 2] if j * 3 + 2 < len(kp) else Float32(0.0)
                    var off = (t * 17 + j) * 3
                    inp.f[off + 0] = x
                    inp.f[off + 1] = y
                    inp.f[off + 2] = c
            self.motionbert.set_input(in_name, inp^)
            self.motionbert.run()
            var out_names = self.motionbert.output_names()
            if len(out_names) == 0:
                raise Error("rgbmocap: motionbert_dstformer.onnx produced no output")
            var o3 = self.motionbert.output(out_names[0])
            for t in range(c_valid):
                var dst_f = c_start + t
                if dst_f < 0 or dst_f >= nf:
                    continue
                # Triangular interior weight favors frames farthest from window boundary
                var dist_edge = min(Float32(t + 1), Float32(win - t))
                var w_t = Float32(1.0) if len(chunks) == 1 else max(Float32(0.05), min(Float32(1.0), dist_edge / max(Float32(1.0), half_win)))
                acc_w[dst_f] += w_t
                for j in range(17):
                    var off = (t * 17 + j) * 3
                    var pt = (
                        Vec3(o3.f[off + 0], -o3.f[off + 1] + Float32(0.92), o3.f[off + 2])
                        if off + 2 < len(o3.f)
                        else Vec3(0.0, 0.92, 0.0)
                    )
                    acc_pts[dst_f * 17 + j] = acc_pts[dst_f * 17 + j] + pt * w_t

        for f in range(nf):
            var inv_w = Float32(1.0) / max(Float32(1.0e-6), acc_w[f])
            var pts = List[Vec3](capacity=17)
            for j in range(17):
                pts.append(acc_pts[f * 17 + j] * inv_w)
            out.append(pts^)
        return out^

    @staticmethod
    def solve_soma77_frame(
        kpts3d_17: List[Vec3],
        kpts_conf_17: List[Float32],
        frame_idx: Int,
        timestamp: Float32,
        foot_contact_y_thresh: Float32 = Float32(0.08),
    ) -> MocapFrame:
        """Lifts 17 3D keypoints into SOMA-77 positions and solves full anatomical joint orientations."""
        return lift_coco17_3d_to_soma77_frame(
            kpts3d_17, kpts_conf_17, frame_idx, timestamp, foot_contact_y_thresh
        )

    def lift_2d_sequence_to_soma77(
        mut self,
        kpts2d_seq: List[List[Float32]],
        width: Int,
        height: Int,
        fps: Float32 = Float32(30.0),
    ) raises -> List[MocapFrame]:
        """Lifts a 2D keypoint sequence via MotionBERT and solves SOMA-77 joint orientations per frame."""
        var actual_fps = fps if fps > Float32(0.0) else Float32(30.0)
        var kpts3d = self.lift_2d_sequence_to_3d(kpts2d_seq, width, height)
        var frames = List[MocapFrame](capacity=len(kpts3d))
        for f in range(len(kpts3d)):
            var confs = List[Float32](capacity=17)
            for j in range(17):
                confs.append(kpts2d_seq[f][j * 3 + 2] if j * 3 + 2 < len(kpts2d_seq[f]) else Float32(0.9))
            frames.append(Self.solve_soma77_frame(kpts3d[f], confs, f, Float32(f) / actual_fps))
        return frames^


def _run_rtmpose_mbert_impl(
    frames_rgb: List[GxFrame],
    width: Int,
    height: Int,
    fps: Float32,
    model_dir: String,
    track_box: MocapBBox,
    use_gpu: Bool,
    selected_track_id: Int,
    detections_per_frame: List[List[MocapBBox]],
) raises -> MocapTake:
    """Internal RTMPose + MotionBERT ONNX runner with per-frame multi-person `track_person_boxes`
    and keypoint-derived bounding-box propagation (#053)."""
    var actual_fps = fps if fps > Float32(0.0) else Float32(30.0)
    var runner = RtmPoseMotionBertRunner(model_dir, gpu=use_gpu)
    var default_box = track_box
    if default_box.width() <= Float32(1.0) or default_box.height() <= Float32(1.0):
        default_box = MocapBBox(
            Float32(width) * Float32(0.15),
            Float32(height) * Float32(0.05),
            Float32(width) * Float32(0.85),
            Float32(height) * Float32(0.95),
            Float32(1.0),
        )
    var nf = len(frames_rgb)
    var kpts2d = List[List[Float32]](capacity=nf)
    var tracks = List[MocapTrack]()
    var resolved_tid = selected_track_id if selected_track_id > 0 else 1

    if len(detections_per_frame) > 0:
        tracks = track_person_boxes(detections_per_frame, iou_threshold=Float32(0.30), max_missed_frames=8)
        resolved_tid = resolve_selected_track(tracks, selected_track_id)
        var sel_res = select_track_boxes_for_frames(tracks, nf, resolved_tid, default_box)
        resolved_tid = sel_res[0]
        ref frame_boxes = sel_res[1]
        for f in range(nf):
            kpts2d.append(runner.detect_2d_frame(frames_rgb[f], frame_boxes[f]))
    else:
        var kp_dets = List[List[MocapBBox]](capacity=nf)
        var cur_box = default_box
        for f in range(nf):
            var kp = runner.detect_2d_frame(frames_rgb[f], cur_box)
            var next_box = bbox_from_keypoints_2d(kp, width, height, cur_box)
            var fd = List[MocapBBox](capacity=1)
            fd.append(next_box)
            kp_dets.append(fd^)
            cur_box = next_box
            kpts2d.append(kp^)
        tracks = track_person_boxes(kp_dets, iou_threshold=Float32(0.15), max_missed_frames=8)
        resolved_tid = resolve_selected_track(tracks, selected_track_id)

    var kpts3d = runner.lift_2d_sequence_to_3d(kpts2d, width, height)

    var skel = soma77_skeleton()
    var take = MocapTake()
    take.name = "RTMPose + MotionBERT Capture"
    take.backend_id = MOCAP_BACKEND_RTMPOSE_MBERT
    take.fps = actual_fps
    take.source_path = model_dir
    take.joint_names = skel.names.copy()
    take.parent_indices = skel.parents.copy()
    take.selected_track_id = resolved_tid
    take.tracks = tracks^
    for f in range(nf):
        var confs = List[Float32](capacity=17)
        for j in range(17):
            confs.append(kpts2d[f][j * 3 + 2] if j * 3 + 2 < len(kpts2d[f]) else Float32(0.9))
        var mf = lift_coco17_3d_to_soma77_frame(kpts3d[f], confs, f, Float32(f) / actual_fps)
        take.frames.append(mf^)
    take.foot_slide_before_cm = _estimate_contact_foot_slide_cm(
        take.frames, SOMA77_LEFT_FOOT, SOMA77_RIGHT_FOOT
    )
    take.foot_slide_after_cm = take.foot_slide_before_cm
    return take^


def run_rtmpose_mbert_image_sequence(
    frames_rgb: List[GxFrame],
    width: Int,
    height: Int,
    fps: Float32,
    model_dir: String,
    track_box: MocapBBox = MocapBBox(),
    use_gpu: Bool = True,
    selected_track_id: Int = -1,
    allow_cpu_fallback: Bool = True,
    detections_per_frame: List[List[MocapBBox]] = List[List[MocapBBox]](),
) raises -> MocapTake:
    """Runs Pure-Mojo `rtmpose_body.onnx` + `motionbert_dstformer.onnx` over RGB frames -> SOMA-77
    `MocapTake`, propagating per-frame bounding boxes through `track_person_boxes` with multi-person
    `selected_track_id` selection (`-1` auto-selects primary) and automatic GPU->CPU fallback."""
    if len(frames_rgb) == 0:
        raise Error("rgbmocap: run_rtmpose_mbert_image_sequence received 0 frames")
    if use_gpu and allow_cpu_fallback:
        try:
            return _run_rtmpose_mbert_impl(
                frames_rgb,
                width,
                height,
                fps,
                model_dir,
                track_box,
                True,
                selected_track_id,
                detections_per_frame,
            )
        except:
            return _run_rtmpose_mbert_impl(
                frames_rgb,
                width,
                height,
                fps,
                model_dir,
                track_box,
                False,
                selected_track_id,
                detections_per_frame,
            )
    return _run_rtmpose_mbert_impl(
        frames_rgb,
        width,
        height,
        fps,
        model_dir,
        track_box,
        use_gpu,
        selected_track_id,
        detections_per_frame,
    )
