"""Flint Studio Async AI Generation, Kimodo/RGBMocap, Asset Validation, Packaging & Build Jobs
(`flint.studio.studio_ai_jobs`).

Extracted out of `studio_app.mojo` (`#100`, `#101`, `#054`, `#053`, `#090`) to isolate:
  - Async/sync Kimodo text-to-motion job submission, polling, status & clip commit (`_PendingKimodoJob`,
    calling the canonical `KimodoWorker` / `KimodoTokenizer` / `KimodoTextEncoder` interface cleanly)
  - RGBMocap capture (with configurable frame cap & CPU fallback), IK retarget apply & BVH/GLB export
  - Asset payload validation, standalone project packaging & canonical `.flint/gen/.siglip_*.flsg` indexing
  - Agent prompt enrichment (`AgentMemoryStore` + `BrushToolState` + `DirectorGraph` + user edit diffs)
  - Async art-tool & gameplay hot-reload build polling
"""
from std.atomic import Atomic, Ordering
from std.collections import List, Optional
from std.math import isfinite, max, min
from std.memory import Pointer
from flint.core.jobs import JOB_PRIO_LOW, NO_JOB, JobPool
from flint.anim.flanim_ecs import load_flanim_bytes
from flint.anim.flrig import load_flrig_bytes
from flint.anim.neural_motion import NeuralInbetweenComponent, NeuralMotionClip
from flint.anim.plugin import AnimAssetCache, AnimatorComponent, SkeletonComponent
from flint.anim.retarget import clip_to_animation
from flint.anim.retarget_ik import retarget_mb_clip_ik
from flint.app.engine_app import EngineApp, Resources
from flint.assets.flmat import load_flmat_bytes
from flint.assets.glb_native import parse_native_glb
from flint.assets.image import decode_png
from flint.assets.jpeg import decode_image_auto
from flint.audio.qoa import decode_qoa
from flint.core.math import Quat, Vec3
from flint.core.serial import fnv64
from flint.ecs.world import Entity
from flint.ml.gemx import load_frames, png_frame_paths
from flint.ml.kimodo import KimodoConditioner
from flint.ml.kimodo_text import KimodoTextEncoder, KimodoTokenizer
from flint.ml.neural_motion_bridge import KimodoWorker
from flint.ml.rgbmocap import (
    MOCAP_BACKEND_RTMPOSE_MBERT,
    MocapBBox,
    MocapTake,
    export_mocap_take_bvh,
    export_mocap_take_glb,
    find_gemx_model_dir,
    find_rtmpose_mbert_model_dir,
    mocap_take_to_mb_clip,
    mocap_take_to_native_animation,
    mocap_take_to_native_model,
    run_gemx_image_sequence,
    run_rtmpose_mbert_image_sequence,
)
from flint.ml.siglip.model import SiglipModel
from flint.ml.siglip.search import AssetIndex
from flint.platform.audio import decode_wav
from flint.platform.os import (
    env_value,
    file_size,
    is_directory,
    is_symlink,
    make_dirs,
    parent_directory,
    run_process_redirected,
)
from flint.procedural.model_assembly import evaluate_model_source
from flint.scene.scene import load_flprefab_bytes
from flint.scene.transform_hierarchy import LocalTransform
from flint.devtools.job_runner import JOB_SUCCEEDED, JobRunner
from flint.devtools.problems import DIAG_ERROR as CODE_DIAG_ERROR
from flint.devtools.problems import DIAG_SRC_BUILD as CODE_DIAG_SRC_BUILD
from flint.devtools.problems import DIAG_WARNING as CODE_DIAG_WARNING
from flint.devtools.problems import Diagnostic as CodeDiagnostic
from flint.studio.asset_index import (
    canonical_studio_siglip_roots,
    update_asset_index_roots,
)
from flint.studio.agent_director import DirectorGraph
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.brush_tool import BrushToolState
from flint.studio.code_drawer import (
    BUILD_STATUS_ERROR,
    BUILD_STATUS_OK,
    CodeDrawer,
)
from flint.studio.mocap_panel import MocapStudioState
from flint.studio.notifications import JOB_KIND_ASSET_IMPORT, JobProgressTracker
from flint.studio.studio_ecs_sync import StudioEntityView
from flint.studio.studio_scene_io import is_valid_profile_name, read_package_log_tail
from flint.studio.studio_undo import EditorTransaction
from flint.studio.timeline_panel import TimelinePanelState

@fieldwise_init
struct _PendingKimodoJob(Copyable, Movable):
    """Tracks an in-flight non-blocking `KimodoWorker.submit_async` job (`#054`)."""
    var job_id: Int
    var slot: Int
    var prompt: String
    var target_entity_id: Int
    var fps: Float32
    var seed: UInt32
    var used_onnx: Bool
    var used_text_enc: Bool
    var completed: Bool
    var ok: Bool
    var out_frames: Int
    var out_channels: Int
    var status: String
    var encoded_off_thread: Bool
    var steps: Int
    var text_guidance: Float32
    var spatial_guidance: Float32
    var spatial_constraint_count: Int


comptime MOCAP_JOB_IDLE: Int64 = 0
comptime MOCAP_JOB_RUNNING: Int64 = 1
comptime MOCAP_JOB_READY: Int64 = 2


struct _MocapCaptureJobBox(Movable):
    """Heap-pinned single-slot job state for background `JobPool` RGBMocap capture (`#053`)."""
    var state: Atomic[Int64]
    var jid: UInt64
    var src: String
    var model_dir: String
    var b_name: String
    var use_rtmpose: Bool
    var eff_limit: Int
    var prefer_gpu: Bool
    var track_id: Int
    var ok: Bool
    var used_cpu_fallback: Bool
    var error_msg: String
    var take: MocapTake

    def __init__(out self):
        self.state = Atomic[Int64](MOCAP_JOB_IDLE)
        self.jid = UInt64(0)
        self.src = String("")
        self.model_dir = String("")
        self.b_name = String("GEM-X")
        self.use_rtmpose = False
        self.eff_limit = 600
        self.prefer_gpu = True
        self.track_id = 0
        self.ok = False
        self.used_cpu_fallback = False
        self.error_msg = String("")
        self.take = MocapTake()


def _mocap_capture_worker_entry(box_addr: Int, _job_idx: Int):
    ref box = Pointer[_MocapCaptureJobBox, origin=MutAnyOrigin](unsafe_from_address=box_addr)[unsafe_offset=0]
    try:
        var frames = load_frames(box.src, limit=box.eff_limit)
        var fw = frames[0].width
        var fh = frames[0].height
        var take: MocapTake
        var used_cpu_fb = False
        if box.prefer_gpu:
            try:
                take = (
                    run_rtmpose_mbert_image_sequence(
                        frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=True, selected_track_id=box.track_id
                    )
                    if box.use_rtmpose
                    else run_gemx_image_sequence(
                        frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=True, selected_track_id=box.track_id
                    )
                )
            except:
                used_cpu_fb = True
                take = (
                    run_rtmpose_mbert_image_sequence(
                        frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=False, selected_track_id=box.track_id
                    )
                    if box.use_rtmpose
                    else run_gemx_image_sequence(
                        frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=False, selected_track_id=box.track_id
                    )
                )
        else:
            used_cpu_fb = True
            take = (
                run_rtmpose_mbert_image_sequence(
                    frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=False, selected_track_id=box.track_id
                )
                if box.use_rtmpose
                else run_gemx_image_sequence(
                    frames, fw, fh, Float32(30.0), box.model_dir, MocapBBox(), use_gpu=False, selected_track_id=box.track_id
                )
            )
        take.source_path = box.src
        box.take = take^
        box.used_cpu_fallback = used_cpu_fb
        box.ok = True
        box.error_msg = String("")
    except err:
        box.ok = False
        box.error_msg = String(err)
    box.state.store[ordering=Ordering.release](MOCAP_JOB_READY)



def ai_validate_asset_payload(lower_path: String, raw: List[UInt8]) -> Tuple[Bool, String]:
    if len(raw) == 0:
        return (False, "empty asset file")
    if lower_path.endswith(".flmodel"):
        if len(raw) > 1024 * 1024:
            return (False, "recipe exceeds 1 MiB")
        try:
            var source = String(from_utf8=raw.copy())
            _ = evaluate_model_source(source, 32, 40)
            return (True, "")
        except e:
            return (False, String(e))
    if lower_path.endswith(".glb"):
        if len(raw) < 12 or raw[0] != 0x67 or raw[1] != 0x6C or raw[2] != 0x54 or raw[3] != 0x46:
            return (False, "invalid GLB header")
        var mdl = parse_native_glb(raw)
        if not mdl.loaded() or (len(mdl.meshes) == 0 and len(mdl.animations) == 0):
            return (False, "corrupt or empty GLB payload")
        return (True, "")
    if lower_path.endswith(".png"):
        var img = decode_png(raw, 4096)
        if not img.valid or img.width <= 0 or img.height <= 0:
            return (False, "corrupt PNG payload")
        return (True, "")
    if lower_path.endswith(".jpg") or lower_path.endswith(".jpeg"):
        var img = decode_image_auto(raw, 4096)
        if not img.valid or img.width <= 0 or img.height <= 0:
            return (False, "corrupt image payload")
        return (True, "")
    if lower_path.endswith(".wav"):
        var wav = decode_wav(raw)
        if not wav.valid:
            return (False, "corrupt WAV payload")
        return (True, "")
    if lower_path.endswith(".qoa"):
        var qoa = decode_qoa(raw)
        if not qoa.valid:
            return (False, "corrupt QOA payload")
        return (True, "")
    if lower_path.endswith(".flmat"):
        try:
            _ = load_flmat_bytes(raw)
            return (True, "")
        except err:
            return (False, "invalid .flmat: " + String(err))
    if lower_path.endswith(".flprefab"):
        try:
            _ = load_flprefab_bytes(raw)
            return (True, "")
        except err:
            return (False, "invalid .flprefab: " + String(err))
    if lower_path.endswith(".flrig"):
        try:
            _ = load_flrig_bytes(raw)
            return (True, "")
        except err:
            return (False, "invalid .flrig: " + String(err))
    if lower_path.endswith(".flanim"):
        try:
            _ = load_flanim_bytes(raw)
            return (True, "")
        except err:
            return (False, "invalid .flanim: " + String(err))
    if lower_path.endswith(".flpk"):
        if len(raw) < 4 or raw[0] != 0x46 or raw[1] != 0x4C or raw[2] != 0x50 or raw[3] != 0x4B:
            return (False, "invalid .flpk header")
        return (True, "")
    if lower_path.endswith(".flscn") or lower_path.endswith(".flscnb") or lower_path.endswith(".flscene") or lower_path.endswith(".json") or lower_path.endswith(".hdr") or lower_path.endswith(".exr") or lower_path.endswith(".ttf") or lower_path.endswith(".otf"):
        return (True, "")
    return (False, "unsupported asset extension")


def ai_package_project(
    project_root: String,
    launcher_path: String,
    output_dir: String = "",
    profile: String = "",
    loose_assets: Bool = False,
    target: String = "",
) -> Tuple[Bool, String]:
    """Packages the open project into a standalone bundle via `tools/flint.sh package`."""
    var proj = project_root if project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
    while proj.byte_length() > 1 and proj.endswith("/"):
        var trimmed = String(proj[byte=0 : proj.byte_length() - 1])
        proj = trimmed^
    if proj.byte_length() == 0 or not is_directory(proj, follow_symlinks=True):
        return (False, "no valid project_root is open")
    if target.byte_length() == 0 and file_size(proj + "/flint.toml") < 0:
        return (False, "project flint.toml not found in " + proj)
    if profile.byte_length() > 0 and target.byte_length() > 0:
        return (False, "cannot specify both profile and target")
    if profile.byte_length() > 0 and not is_valid_profile_name(profile):
        return (False, "invalid profile name: " + profile)
    if target.byte_length() > 0:
        if target.startswith("-") or target.find("..").or_else(-1) >= 0:
            return (False, "invalid target: " + target)
        for b in target.as_bytes():
            if b < 32 or b == 92 or b == 127:
                return (False, "invalid target bytes")

    var launcher = launcher_path
    if launcher.byte_length() == 0:
        return (False, "could not locate tools/flint.sh launcher")

    var abs_out: String
    if output_dir.byte_length() > 0:
        if output_dir.startswith("/"):
            abs_out = output_dir
        else:
            abs_out = (proj + "/" + output_dir) if proj != "/" else ("/" + output_dir)
    elif profile.byte_length() > 0:
        abs_out = proj + "/build/packages/" + profile
    else:
        abs_out = proj + "/dist/package"

    if is_symlink(abs_out) or (file_size(abs_out) >= 0 and not is_directory(abs_out, follow_symlinks=False)):
        return (False, "output_dir exists and is not a directory: " + abs_out)

    var build_dir = proj + "/build"
    _ = make_dirs(build_dir)
    var log_path = build_dir + "/package.log"

    var args = List[String]()
    args.append("/bin/bash")
    args.append(launcher)
    args.append("package")
    args.append("--out")
    args.append(abs_out)
    if profile.byte_length() > 0:
        args.append("--profile")
        args.append(profile)
    if loose_assets:
        args.append("--loose-assets")
    if target.byte_length() > 0:
        args.append("--target")
        args.append(target)

    var rc = run_process_redirected(args, cwd=proj, log_path=log_path)
    if rc != Int32(0):
        var tail = read_package_log_tail(log_path)
        var msg = "package failed (exit " + String(Int(rc)) + ")"
        if tail.byte_length() > 0:
            msg += ": " + tail
        return (False, msg)
    if file_size(abs_out + "/run.sh") <= 0:
        return (False, "package finished without executable run.sh at " + abs_out)
    return (True, abs_out)


def ai_canonical_siglip_cache_path(project_root: String, model_name: String) -> String:
    """Returns canonical `.flint/gen/.siglip_<model>.flsg` cache path (`#090`)."""
    var base = project_root if project_root.byte_length() > 0 else String(".")
    var gen_dir = base + "/.flint/gen"
    _ = make_dirs(gen_dir)
    return gen_dir + "/.siglip_" + model_name + ".flsg"


def ai_index_creative_asset_siglip(project_root: String, asset: String) -> Bool:
    """Updates canonical `.flint/gen/.siglip_<model>.flsg` across multi-root workspace directories
    (`.flint/gen`, `creative/runs`, `assets`) when `FLINT_SIGLIP_DIR` is configured (`#090`)."""
    var siglip_dir = env_value("FLINT_SIGLIP_DIR")
    if siglip_dir.byte_length() == 0 or project_root.byte_length() == 0:
        return False
    if not (asset.endswith(".glb") or asset.endswith(".png")):
        return False
    try:
        var sm = SiglipModel.load(siglip_dir, False)
        var cache_path = ai_canonical_siglip_cache_path(project_root, sm.name)
        var idx = AssetIndex.open(cache_path, sm)
        var roots = canonical_studio_siglip_roots(project_root)
        _ = update_asset_index_roots(idx, sm, project_root, roots)
        return idx.save(cache_path)
    except:
        return False

def ai_user_edits_since(
    undo_stack: List[EditorTransaction],
    entities: List[StudioEntityView],
    undo_redo_tx_marks: List[UInt64],
    undo_redo_seqs: List[UInt64],
    undo_redo_labels: List[String],
    agent_turn_tx_mark: UInt64,
    agent_turn_history_mark: UInt64,
    mark: UInt64,
    limit: Int = 12,
) -> List[String]:
    """The user's own undo entries (not an agent's) and user undo/redo of agent edits from
    `mark` on, oldest first, as "label (entity)" lines: what the agent has not seen yet."""
    var out = List[String]()
    if mark == UInt64(0):
        return out^
    var note_idx = 0
    var n_notes = len(undo_redo_tx_marks)
    while note_idx < n_notes:
        if undo_redo_tx_marks[note_idx] < mark:
            note_idx += 1
            continue
        if mark == agent_turn_tx_mark and undo_redo_seqs[note_idx] <= agent_turn_history_mark:
            note_idx += 1
            continue
        break
    for i in range(len(undo_stack)):
        ref tx = undo_stack[i]
        while note_idx < n_notes and undo_redo_tx_marks[note_idx] <= tx.tx_id:
            if (
                undo_redo_tx_marks[note_idx] >= mark
                and not (
                    mark == agent_turn_tx_mark
                    and undo_redo_seqs[note_idx] <= agent_turn_history_mark
                )
            ):
                out.append(undo_redo_labels[note_idx])
            note_idx += 1
        if tx.agent_id != 0 or tx.tx_id < mark:
            continue
        var line = tx.label if tx.label.byte_length() > 0 else String("Edit")
        if tx.entity_id >= 0 and tx.entity_id < len(entities) and entities[tx.entity_id].alive:
            line += " (" + entities[tx.entity_id].name + ")"
        out.append(line)
    while note_idx < n_notes:
        if (
            undo_redo_tx_marks[note_idx] >= mark
            and not (
                mark == agent_turn_tx_mark
                and undo_redo_seqs[note_idx] <= agent_turn_history_mark
            )
        ):
            out.append(undo_redo_labels[note_idx])
        note_idx += 1
    var safe_lim = max(0, limit)
    if len(out) > safe_lim:
        var trimmed = List[String]()
        trimmed.append(String(len(out) - safe_lim) + " earlier edits")
        for i in range(len(out) - safe_lim, len(out)):
            trimmed.append(out[i])
        return trimmed^
    return out^


def ai_compose_agent_prompt(
    resources: Resources,
    recent_edits: List[String],
    text: String,
    steering: Bool,
) -> String:
    """The user's words, enriched with query-scored `.flint/memory/` digest, recent semantic
    scene diff, active AI lasso region, active Director stage brief, steer notice, and user edits."""
    var out = String()
    var query = text
    var dir_opt = resources.get_ptr[DirectorGraph]()
    if dir_opt:
        var sid = dir_opt.value()[unsafe_offset=0].active_running_stage()
        if sid >= 0 and sid < len(dir_opt.value()[unsafe_offset=0].nodes):
            if query.byte_length() > 0:
                query += " "
            query += (
                dir_opt.value()[unsafe_offset=0].nodes[sid].name
                + " "
                + dir_opt.value()[unsafe_offset=0].nodes[sid].prompt_template
            )
    var mem_opt = resources.get_ptr[AgentMemoryStore]()
    if mem_opt:
        ref ms = mem_opt.value()[unsafe_offset=0]
        if len(ms.decisions) > 0 or len(ms.materials) > 0 or len(ms.regressions) > 0 or ms.loaded:
            var dig = ms.build_preamble_digest(1400, query)
            if dig.byte_length() > 0:
                out += "[Project Memory]\n" + dig + "\n"
        if ms.last_diff.total_changes() > 0:
            out += "[Recent Scene Diff] " + ms.last_diff.to_json() + "\n"
    var brush_opt = resources.get_ptr[BrushToolState]()
    if brush_opt and brush_opt.value()[unsafe_offset=0].ai_lasso.active:
        out += "[AI Lasso Region] " + brush_opt.value()[unsafe_offset=0].ai_lasso.to_mcp_json() + "\n"
    if dir_opt:
        var sid = dir_opt.value()[unsafe_offset=0].active_running_stage()
        if sid >= 0:
            out += "[Active Director Stage] " + dir_opt.value()[unsafe_offset=0].stage_prompt(sid) + "\n"
    if steering:
        out += "[Steering] The user stopped your last turn to redirect you. Keep what you already did unless this says otherwise.\n"
    if len(recent_edits) > 0:
        out += "[User edits] Since your last prompt the user changed the scene by hand. Build on these; do not undo them:\n"
        for i in range(len(recent_edits)):
            out += "- " + recent_edits[i] + "\n"
    if out.byte_length() == 0:
        return text
    if text.byte_length() == 0:
        return out
    return out + "\n" + text



def _ai_hash_str_u64(s: String) -> UInt64:
    var b = s.as_bytes()
    var raw = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        raw.append(b[i])
    return fnv64(raw)


def _ai_basename(path: String) -> String:
    var slash = path.rfind("/").or_else(-1)
    return String(path[byte=slash + 1 :]) if slash >= 0 else path


def ai_submit_mocap_capture_async(
    mut pool: JobPool,
    mut job_box: List[_MocapCaptureJobBox],
    mut job_handle: Int,
    mut mocap: MocapStudioState,
    mut job_tracker: JobProgressTracker,
    eff_limit: Int,
    prefer_gpu: Bool,
    mut last_used_cpu_fallback: Bool,
    mut last_frame_limit: Int,
) -> Tuple[Bool, String, Int, Float32]:
    """Submits RGBMocap capture (`#053`) onto background `JobPool` so ONNX inference never blocks
    Studio's UI frame loop. Fast validation/demo paths resolve immediately.
    Returns `(submitted_async, toast_msg, toast_level, toast_dur)`."""
    last_frame_limit = eff_limit
    if len(job_box) == 0:
        job_box.append(_MocapCaptureJobBox())
    var st = job_box[0].state.load[ordering=Ordering.acquire]()
    if st == MOCAP_JOB_RUNNING:
        return (True, "RGBMocap capture already running in background...", 1, Float32(2.0))
    last_used_cpu_fallback = False
    var b_idx = max(0, min(len(mocap.backends) - 1, mocap.selected_backend))
    var has_backend = len(mocap.backends) > 0
    var runner_ok = has_backend and mocap.backends[b_idx].runner_available
    var has_weights = has_backend and mocap.backends[b_idx].weights_present
    var b_name = mocap.backends[b_idx].name if has_backend else String("GEM-X")
    var jid = job_tracker.start_job(
        JOB_KIND_ASSET_IMPORT,
        "RGBMocap: " + b_name,
        cancellable=False,
        always_show_pill=False,
    )
    if not runner_ok:
        mocap.status_message = b_name + " runner unavailable (experimental — switch to GEM-X or Demo)"
        _ = job_tracker.complete_job(jid, False, "Backend runner unavailable")
        return (False, b_name + " ONNX runner is experimental/unavailable — switch to GEM-X or click Demo", 1, Float32(4.0))
    if not has_weights:
        var hint_cmd = (
            "install RTMPose + MotionBERT ONNX weights"
            if mocap.selected_backend == MOCAP_BACKEND_RTMPOSE_MBERT
            else "run python tools/gemx/export.py"
        )
        if not mocap.has_take:
            mocap.load_demo_take()
        mocap.status_message = b_name + " cache empty — " + hint_cmd + " (demo take active)"
        _ = job_tracker.complete_job(jid, True, "Demo take active (weights missing)")
        return (False, b_name + " cache empty — " + hint_cmd + " (using 90f demo take)", 1, Float32(4.0))
    var src = String(mocap.source_path.strip())
    if src.byte_length() == 0 or src.startswith("demo://"):
        job_tracker.update_job(jid, Float32(0.5), "Cleaning demo SOMA-77 take...")
        if not mocap.has_take:
            mocap.load_demo_take()
        else:
            mocap.recompute_cleanup()
        mocap.status_message = (
            "Cleaned " + String(mocap.clean_take.num_frames()) + "f demo take (set a PNG frame folder for live GEM-X capture)"
        )
        _ = job_tracker.complete_job(jid, True, "Demo take cleaned")
        return (
            False,
            "Cleaned demo take (" + String(mocap.clean_take.num_frames()) + "f) — set a PNG frame folder in Source for live GEM-X capture",
            0,
            Float32(3.5),
        )
    var use_rtmpose = mocap.selected_backend == MOCAP_BACKEND_RTMPOSE_MBERT
    if not is_directory(src, follow_symlinks=True) or len(png_frame_paths(src)) == 0:
        mocap.status_message = b_name + " expects a PNG frame folder (no .png files in: " + src + ")"
        _ = job_tracker.complete_job(jid, False, "Source is not a PNG frame folder")
        return (False, b_name + " requires a PNG frame folder (ffmpeg -i video.mp4 frames/%05d.png): " + src, 1, Float32(4.5))
    var model_dir = find_rtmpose_mbert_model_dir() if use_rtmpose else find_gemx_model_dir()
    if model_dir.byte_length() == 0:
        mocap.status_message = b_name + " weights directory not found in cache"
        _ = job_tracker.complete_job(jid, False, "Model weights directory missing")
        return (False, b_name + " model weights not found on disk — re-probe cache", 2, Float32(4.0))

    job_tracker.update_job(jid, Float32(0.2), "Queued " + b_name + " capture on worker thread...")
    ref box = job_box[0]
    box.jid = jid
    box.src = src
    box.model_dir = model_dir
    box.b_name = b_name
    box.use_rtmpose = use_rtmpose
    box.eff_limit = eff_limit
    box.prefer_gpu = prefer_gpu
    box.track_id = mocap.selected_track_id
    box.ok = False
    box.used_cpu_fallback = False
    box.error_msg = String("")
    box.take = MocapTake()
    box.state.store[ordering=Ordering.release](MOCAP_JOB_RUNNING)
    var box_addr = Int(job_box.unsafe_ptr())
    if pool.workers > 0 and pool.address != 0:
        var h = pool.create(_mocap_capture_worker_entry, box_addr, chunks=1)
        if h != NO_JOB:
            job_handle = h
            pool.submit(h, priority=JOB_PRIO_LOW)
            mocap.status_message = "Running " + b_name + " capture in background (" + src + ")..."
            return (True, "Started background " + b_name + " capture from " + src, 0, Float32(2.5))
    # Fallback when JobPool has no worker threads (e.g. headless single-thread test)
    _mocap_capture_worker_entry(box_addr, 0)
    job_handle = NO_JOB
    var polled = ai_poll_mocap_capture(pool, job_box, job_handle, mocap, job_tracker, last_used_cpu_fallback)
    return (False, polled[1], polled[2], polled[3])


def ai_poll_mocap_capture(
    mut pool: JobPool,
    mut job_box: List[_MocapCaptureJobBox],
    mut job_handle: Int,
    mut mocap: MocapStudioState,
    mut job_tracker: JobProgressTracker,
    mut last_used_cpu_fallback: Bool,
) -> Tuple[Bool, String, Int, Float32]:
    """Non-blocking per-frame poll for background RGBMocap capture (`#053`).
    Returns `(completed_now, toast_msg, toast_level, toast_dur)`."""
    if len(job_box) == 0:
        return (False, String(""), 0, Float32(0.0))
    if job_box[0].state.load[ordering=Ordering.acquire]() != MOCAP_JOB_READY:
        return (False, String(""), 0, Float32(0.0))
    if job_handle != NO_JOB and pool.address != 0:
        pool.wait(job_handle)
    job_handle = NO_JOB
    ref box = job_box[0]
    var b_name = box.b_name
    var src = box.src
    var jid = box.jid
    var ok = box.ok
    var used_cpu_fb = box.used_cpu_fallback
    var err_msg = box.error_msg
    var take_out = MocapTake()
    if ok:
        take_out = box.take.copy()
    box.take = MocapTake()
    box.state.store[ordering=Ordering.release](MOCAP_JOB_IDLE)
    if ok:
        last_used_cpu_fallback = used_cpu_fb
        mocap.raw_take = take_out^
        mocap.has_take = mocap.raw_take.num_frames() > 0
        mocap.recompute_cleanup()
        var nf = mocap.clean_take.num_frames()
        var fb_tag = String(" [CPU fallback]") if used_cpu_fb else String("")
        mocap.status_message = "Captured " + String(nf) + "f via " + b_name + fb_tag + " (" + src + ")"
        _ = job_tracker.complete_job(jid, True, mocap.status_message)
        return (True, b_name + " captured " + String(nf) + " frames" + fb_tag + " from " + src, 0, Float32(3.5))
    mocap.status_message = b_name + " capture failed: " + err_msg
    _ = job_tracker.complete_job(jid, False, mocap.status_message)
    return (True, b_name + " capture failed: " + err_msg, 2, Float32(4.5))


def ai_trigger_mocap_capture(
    mut mocap: MocapStudioState,
    mut job_tracker: JobProgressTracker,
    eff_limit: Int,
    prefer_gpu: Bool,
    mut last_used_cpu_fallback: Bool,
    mut last_frame_limit: Int,
) -> Tuple[String, Int, Float32]:
    """Runs RGBMocap capture (GEM-X or RTMPose+MotionBERT) with configurable frame cap & CPU fallback (`#053`).
    Returns `(toast_msg, toast_level, toast_dur)`."""
    last_used_cpu_fallback = False
    last_frame_limit = eff_limit
    var b_idx = max(0, min(len(mocap.backends) - 1, mocap.selected_backend))
    var has_backend = len(mocap.backends) > 0
    var runner_ok = has_backend and mocap.backends[b_idx].runner_available
    var has_weights = has_backend and mocap.backends[b_idx].weights_present
    var b_name = mocap.backends[b_idx].name if has_backend else String("GEM-X")
    var jid = job_tracker.start_job(
        JOB_KIND_ASSET_IMPORT,
        "RGBMocap: " + b_name,
        cancellable=False,
        always_show_pill=False,
    )
    if not runner_ok:
        mocap.status_message = b_name + " runner unavailable (experimental — switch to GEM-X or Demo)"
        _ = job_tracker.complete_job(jid, False, "Backend runner unavailable")
        return (b_name + " ONNX runner is experimental/unavailable — switch to GEM-X or click Demo", 1, Float32(4.0))
    if not has_weights:
        var hint_cmd = (
            "install RTMPose + MotionBERT ONNX weights"
            if mocap.selected_backend == MOCAP_BACKEND_RTMPOSE_MBERT
            else "run python tools/gemx/export.py"
        )
        if not mocap.has_take:
            mocap.load_demo_take()
        mocap.status_message = b_name + " cache empty — " + hint_cmd + " (demo take active)"
        _ = job_tracker.complete_job(jid, True, "Demo take active (weights missing)")
        return (b_name + " cache empty — " + hint_cmd + " (using 90f demo take)", 1, Float32(4.0))
    var src = String(mocap.source_path.strip())
    if src.byte_length() == 0 or src.startswith("demo://"):
        job_tracker.update_job(jid, Float32(0.5), "Cleaning demo SOMA-77 take...")
        if not mocap.has_take:
            mocap.load_demo_take()
        else:
            mocap.recompute_cleanup()
        mocap.status_message = (
            "Cleaned " + String(mocap.clean_take.num_frames()) + "f demo take (set a PNG frame folder for live GEM-X capture)"
        )
        _ = job_tracker.complete_job(jid, True, "Demo take cleaned")
        return (
            "Cleaned demo take (" + String(mocap.clean_take.num_frames()) + "f) — set a PNG frame folder in Source for live GEM-X capture",
            0,
            Float32(3.5),
        )
    var use_rtmpose = mocap.selected_backend == MOCAP_BACKEND_RTMPOSE_MBERT
    if not is_directory(src, follow_symlinks=True) or len(png_frame_paths(src)) == 0:
        mocap.status_message = b_name + " expects a PNG frame folder (no .png files in: " + src + ")"
        _ = job_tracker.complete_job(jid, False, "Source is not a PNG frame folder")
        return (b_name + " requires a PNG frame folder (ffmpeg -i video.mp4 frames/%05d.png): " + src, 1, Float32(4.5))
    var model_dir = find_rtmpose_mbert_model_dir() if use_rtmpose else find_gemx_model_dir()
    if model_dir.byte_length() == 0:
        mocap.status_message = b_name + " weights directory not found in cache"
        _ = job_tracker.complete_job(jid, False, "Model weights directory missing")
        return (b_name + " model weights not found on disk — re-probe cache", 2, Float32(4.0))
    job_tracker.update_job(jid, Float32(0.25), "Running " + b_name + " on PNG frames...")
    try:
        var frames = load_frames(src, limit=eff_limit)
        var fw = frames[0].width
        var fh = frames[0].height
        var take: MocapTake
        var used_cpu_fb = False
        var track_id = mocap.selected_track_id
        if prefer_gpu:
            try:
                take = (
                    run_rtmpose_mbert_image_sequence(
                        frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=True, selected_track_id=track_id
                    )
                    if use_rtmpose
                    else run_gemx_image_sequence(
                        frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=True, selected_track_id=track_id
                    )
                )
            except:
                used_cpu_fb = True
                job_tracker.update_job(jid, Float32(0.55), b_name + " GPU unavailable — retrying on CPU...")
                take = (
                    run_rtmpose_mbert_image_sequence(
                        frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=False, selected_track_id=track_id
                    )
                    if use_rtmpose
                    else run_gemx_image_sequence(
                        frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=False, selected_track_id=track_id
                    )
                )
        else:
            used_cpu_fb = True
            take = (
                run_rtmpose_mbert_image_sequence(
                    frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=False, selected_track_id=track_id
                )
                if use_rtmpose
                else run_gemx_image_sequence(
                    frames, fw, fh, Float32(30.0), model_dir, MocapBBox(), use_gpu=False, selected_track_id=track_id
                )
            )
        last_used_cpu_fallback = used_cpu_fb
        take.source_path = src
        mocap.raw_take = take^
        mocap.has_take = mocap.raw_take.num_frames() > 0
        mocap.recompute_cleanup()
        var nf = mocap.clean_take.num_frames()
        var fb_tag = String(" [CPU fallback]") if used_cpu_fb else String("")
        mocap.status_message = "Captured " + String(nf) + "f via " + b_name + fb_tag + " (" + src + ")"
        _ = job_tracker.complete_job(jid, True, mocap.status_message)
        return (b_name + " captured " + String(nf) + " frames" + fb_tag + " from " + src, 0, Float32(3.5))
    except err:
        mocap.status_message = b_name + " capture failed: " + String(err)
        _ = job_tracker.complete_job(jid, False, mocap.status_message)
        return (b_name + " capture failed: " + String(err), 2, Float32(4.5))


def ai_apply_mocap_to_entity(
    mut app: EngineApp,
    mut mocap: MocapStudioState,
    target_id: Int,
    target_e: Entity,
    ename: String,
) -> Tuple[Bool, String, String, Int, Float32]:
    """Attaches cleaned RGBMocap take onto `target_e` (skeletal IK retargeting or root-pose preview).
    Returns `(applied_to_entity, edit_label, toast_msg, toast_level, toast_dur)`."""
    var nf = mocap.clean_take.num_frames()
    var fi = max(0, min(nf - 1, mocap.current_frame))
    var clip_name = mocap.clean_take.name if mocap.clean_take.name.byte_length() > 0 else String("rgbmocap_take")
    if target_e.valid() and app.world.has[SkeletonComponent](target_e):
        var sk_ptr = app.world.get_ptr_mut[SkeletonComponent](target_e)
        var mid = sk_ptr.value()[unsafe_offset=0].model_id if sk_ptr else UInt64(0)
        if mid == 0:
            mid = _ai_hash_str_u64("mocap_entity_" + String(target_id))
            if sk_ptr:
                sk_ptr.value()[unsafe_offset=0].model_id = mid
        var attached_channels = 0
        var clip_idx = 0
        var anim_cache_opt = app.resources.get_ptr_mut[AnimAssetCache]()
        if anim_cache_opt:
            ref anim_cache = anim_cache_opt.value()[unsafe_offset=0]
            var m_idx = anim_cache.find_model(mid)
            if m_idx >= 0:
                var mb_clip = mocap_take_to_mb_clip(mocap.clean_take)
                var ret_res = retarget_mb_clip_ik(mb_clip, anim_cache.models[m_idx])
                var clip = clip_to_animation(ret_res.clip, clip_name)
                if len(clip.channels) == 0:
                    var nj = mocap.clean_take.num_joints()
                    var node_map = List[Int](capacity=nj)
                    var matched_named = 0
                    for j in range(nj):
                        var jname = mocap.clean_take.joint_names[j]
                        var found_node = -1
                        for ni in range(len(anim_cache.models[m_idx].nodes)):
                            if anim_cache.models[m_idx].nodes[ni].name == jname:
                                found_node = ni
                                matched_named += 1
                                break
                        node_map.append(found_node)
                    if matched_named == 0 and len(anim_cache.models[m_idx].nodes) > 0:
                        node_map.clear()
                        var limit_j = min(nj, len(anim_cache.models[m_idx].nodes))
                        for j in range(limit_j):
                            node_map.append(j)
                    clip = mocap_take_to_native_animation(mocap.clean_take, node_map, clip_name)
                attached_channels = len(clip.channels)
                var replace_idx = -1
                for ai in range(len(anim_cache.models[m_idx].animations)):
                    if anim_cache.models[m_idx].animations[ai].name == clip_name:
                        replace_idx = ai
                        break
                if replace_idx >= 0:
                    anim_cache.models[m_idx].animations[replace_idx] = clip^
                    clip_idx = replace_idx
                else:
                    clip_idx = len(anim_cache.models[m_idx].animations)
                    anim_cache.models[m_idx].animations.append(clip^)
                anim_cache.model_versions[m_idx] += 1
            else:
                var model = mocap_take_to_native_model(mocap.clean_take, clip_name)
                attached_channels = len(model.animations[0].channels) if len(model.animations) > 0 else 0
                clip_idx = 0
                anim_cache.register_model(mid, model^)
        var ac_ptr = app.world.get_ptr_mut[AnimatorComponent](target_e)
        if ac_ptr:
            ac_ptr.value()[unsafe_offset=0].clip_index = clip_idx
            ac_ptr.value()[unsafe_offset=0].clip_name = clip_name
            ac_ptr.value()[unsafe_offset=0].playing = True
            ac_ptr.value()[unsafe_offset=0].loop = True
            ac_ptr.value()[unsafe_offset=0].time = Float32(0.0)
        else:
            _ = app.world.insert[AnimatorComponent](
                target_e,
                AnimatorComponent(0, clip_index=clip_idx, clip_name=clip_name, playing=True, loop=True),
            )
        mocap.status_message = "Attached " + String(attached_channels) + "ch clip '" + clip_name + "' -> " + ename
        return (
            True,
            "Apply RGBMocap Clip",
            "Attached MoCap clip '" + clip_name + "' (" + String(attached_channels) + " ch, " + String(nf) + "f) to " + ename,
            0,
            Float32(3.0),
        )
    if target_e.valid():
        var tr_ptr = app.world.get_ptr_mut[LocalTransform](target_e)
        if tr_ptr:
            tr_ptr.value()[unsafe_offset=0].translation = mocap.clean_take.frames[fi].root_pos
            if len(mocap.clean_take.frames[fi].joint_rotations) > 0:
                tr_ptr.value()[unsafe_offset=0].rotation = mocap.clean_take.frames[fi].joint_rotations[0].normalized()
        mocap.status_message = "Root-pose preview (frame " + String(fi + 1) + "/" + String(nf) + ", no skeleton) -> " + ename
        return (
            True,
            "Apply RGBMocap Root-Pose Preview",
            "Applied root-pose preview to " + ename + " (no SkeletonComponent; rig/GLB required for full skeletal playback)",
            1,
            Float32(3.5),
        )
    var preview_clip = mocap_take_to_native_animation(mocap.clean_take, name=clip_name)
    mocap.status_message = "Prepared " + String(len(preview_clip.channels)) + "ch clip (" + String(nf) + "f) — select an entity"
    return (
        False,
        "",
        "Converted MoCap to NativeAnimation (" + String(len(preview_clip.channels)) + " ch, " + String(nf) + "f) — select a rigged entity to attach",
        0,
        Float32(3.0),
    )


def ai_export_mocap_take(mut mocap: MocapStudioState, as_glb: Bool) -> Tuple[Bool, String, Int, Float32]:
    """Exports cleaned RGBMocap take to `.glb` or `.bvh`. Returns `(ok, toast_msg, toast_level, toast_dur)`."""
    if not mocap.has_take or mocap.clean_take.num_frames() <= 0:
        return (False, "No MoCap take loaded to export", 1, Float32(2.5))
    var out_path = String(mocap.output_bvh_path.strip())
    if out_path.byte_length() == 0:
        out_path = "build/mocap_export.glb" if as_glb else "build/mocap_export.bvh"
    if as_glb:
        if out_path.endswith(".bvh"):
            out_path = String(out_path[byte=0 : out_path.byte_length() - 4]) + ".glb"
        elif not out_path.endswith(".glb"):
            out_path = out_path + ".glb"
    var pdir = parent_directory(out_path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    try:
        if as_glb:
            export_mocap_take_glb(mocap.clean_take, out_path)
            mocap.status_message = "Exported GLB (" + String(mocap.clean_take.num_frames()) + "f) -> " + out_path
            return (True, "Exported cleaned MoCap GLB (" + String(mocap.clean_take.num_frames()) + "f) -> " + out_path, 0, Float32(3.0))
        export_mocap_take_bvh(mocap.clean_take, out_path)
        mocap.status_message = "Exported BVH -> " + out_path
        return (True, "Exported cleaned BVH -> " + out_path, 0, Float32(3.0))
    except e:
        mocap.status_message = "Export failed: " + String(e)
        return (False, "MoCap export failed: " + String(e), 2, Float32(3.5))


def ai_commit_kimodo_clip(
    mut app: EngineApp,
    target_e: Entity,
    var gen_clip: NeuralMotionClip,
    eff_prompt: String,
    eff_eid: Int,
    eff_fps: Float32,
    seed: UInt32,
    used_onnx: Bool,
    used_text_enc: Bool,
) -> Tuple[Int, Int, String, String, Bool, Vec3, Quat]:
    """Commits a completed Kimodo `NeuralMotionClip` onto `target_e` and `TimelinePanelState` (`#054`).
    Returns `(out_frames, out_channels, mode_s, status_msg, has_root_pose, root_pos, root_rot)`."""
    var out_frames = max(1, gen_clip.num_frames())
    var out_channels = len(gen_clip.poses[0]) if (len(gen_clip.poses) > 0 and len(gen_clip.poses[0]) > 0) else 22
    var has_root_pose = False
    var root_pos = Vec3()
    var root_rot = Quat()
    if target_e.valid() and app.world.is_alive(target_e):
        var nic = NeuralInbetweenComponent()
        nic.front_clip = gen_clip.copy()
        nic.playback_time = Float32(0.0)
        _ = app.world.insert(target_e, nic^)
        if len(gen_clip.poses) > 0 and len(gen_clip.poses[0]) > 0:
            var p0 = gen_clip.poses[0][0].p
            var q0 = gen_clip.poses[0][0].q
            has_root_pose = True
            root_pos = Vec3(p0.x, p0.y, p0.z)
            root_rot = Quat(q0.x, q0.y, q0.z, q0.w)
    if not app.resources.has[TimelinePanelState]():
        app.insert_resource(TimelinePanelState())
    var tl_opt = app.resources.get_ptr_mut[TimelinePanelState]()
    if tl_opt:
        ref tl = tl_opt.value()[unsafe_offset=0]
        var tid = tl.add_track(2, "Kimodo: " + eff_prompt, eff_eid)
        var cid = tl.add_motionbricks_clip(
            tid,
            eff_eid,
            Float32(0.0),
            Float32(out_frames) / eff_fps,
            "kimodo_pose",
            eff_prompt,
            True,
            UInt64(seed),
        )
        _ = tl.bind_neural_clip(tid, cid, gen_clip^)
    var mode_s = (
        "kimodo_onnx_text_enc" if (used_onnx and used_text_enc)
        else ("kimodo_onnx" if used_onnx else "kimodo_worker_bound")
    )
    var status_msg = "Kimodo (" + mode_s + "): " + String(out_frames) + "f bound to #" + String(eff_eid) + " '" + eff_prompt + "'"
    return (out_frames, out_channels, mode_s, status_msg, has_root_pose, root_pos, root_rot)


def ai_submit_kimodo_generation_async(
    mut app: EngineApp,
    mut kimodo_tok: Optional[KimodoTokenizer],
    mut kimodo_enc: Optional[KimodoTextEncoder],
    mut kimodo_worker: Optional[KimodoWorker],
    mut loaded_dir: String,
    mut loaded_text_path: String,
    mut loaded_tok_path: String,
    mut worker_loads: Int,
    mut jobs: List[_PendingKimodoJob],
    mut next_job_id: Int,
    mut last_status: String,
    prompt: String,
    frames: Int,
    seed: UInt32,
    model_dir: String,
    fps: Float32,
    eff_eid: Int,
    e_bits: UInt64,
    steps: Int = 20,
    text_guidance: Float32 = Float32(2.0),
    spatial_guidance: Float32 = Float32(2.0),
    conditioner: KimodoConditioner = KimodoConditioner(),
) -> Tuple[Bool, Int, Int, Bool, String]:
    """Non-blocking Kimodo submission via `KimodoWorker.load_text_encoder` + `KimodoWorker.submit_async`
    with full `steps` (`2..100`, default `20`), `text_guidance`, `spatial_guidance`, `seed`, and
    `KimodoConditioner` root waypoints / joint keyframes (`#054`): zero UI-thread Llama-3 encoding!"""
    var eff_prompt = prompt if prompt.byte_length() > 0 else String("a person walks forward confidently")
    var n_frames = max(8, min(600, frames))
    var eff_fps = max(Float32(10.0), min(Float32(120.0), fps))
    var eff_steps = max(2, min(100, steps))
    var eff_text_g = max(Float32(0.0), min(Float32(15.0), text_guidance)) if isfinite(text_guidance) else Float32(2.0)
    var eff_spatial_g = max(Float32(0.0), min(Float32(15.0), spatial_guidance)) if isfinite(spatial_guidance) else Float32(2.0)
    var eff_dir = model_dir if model_dir.byte_length() > 0 else env_value("FLINT_KIMODO_DIR")

    if not kimodo_worker or loaded_dir != eff_dir:
        kimodo_worker = KimodoWorker.load_or_fallback(eff_dir, gpu=True)
        loaded_dir = eff_dir
        loaded_text_path = String("")
        loaded_tok_path = String("")
        worker_loads += 1

    var text_path = env_value("FLINT_KIMODO_TEXT_PATH")
    if text_path.byte_length() == 0 and eff_dir.byte_length() > 0:
        text_path = eff_dir + "/text_encoder_q4.bin"
    var tok_path = (eff_dir + "/tokenizer.json") if eff_dir.byte_length() > 0 else String("")
    if (
        text_path.byte_length() > 0
        and file_size(text_path) > 0
        and tok_path.byte_length() > 0
        and file_size(tok_path) > 0
        and (
            not kimodo_worker.value().has_text_encoder()
            or loaded_text_path != text_path
            or loaded_tok_path != tok_path
        )
    ):
        if kimodo_worker.value().load_text_encoder(text_path, tok_path):
            loaded_text_path = text_path
            loaded_tok_path = tok_path

    # Dispatch strictly off-thread via `KimodoWorker.submit_async` carrying the full `KimodoConditioner`
    # (heading, root waypoints, joint keyframes, prefix frames) + `pending_prompt` so `KimodoWorker`
    # automatically binds its heap-pinned `encoder_box`/`tokenizer_box` off-thread (`#054`).
    _ = kimodo_tok
    _ = kimodo_enc
    var used_onnx = kimodo_worker.value().has_model
    var used_text_enc = kimodo_worker.value().has_text_encoder()
    var cond = conditioner.copy()
    cond.set_pending_prompt(eff_prompt)
    var n_spatial = len(cond.spatial_constraints)
    var slot = kimodo_worker.value().submit_async(
        app.pool,
        e_bits,
        cond,
        frames=n_frames,
        steps=eff_steps,
        seed=seed,
        text_guidance=eff_text_g,
        spatial_guidance=eff_spatial_g,
        pending_prompt=eff_prompt,
    )
    if slot < 0:
        last_status = "Kimodo worker busy (no free async slot)"
        return (False, -1, -1, used_onnx, "busy")

    var jid = next_job_id
    next_job_id += 1
    jobs.append(
        _PendingKimodoJob(
            jid, slot, eff_prompt, eff_eid, eff_fps, seed, used_onnx, used_text_enc,
            False, False, 0, 0, "queued", True,
            eff_steps, eff_text_g, eff_spatial_g, n_spatial,
        )
    )
    last_status = "Kimodo queued job #" + String(jid) + " ('" + eff_prompt + "')"
    return (True, jid, slot, used_onnx, "queued")


def ai_poll_art_and_code_builds(
    mut art_jobs: JobRunner,
    mut code_build_jobs: JobRunner,
    mut code_build_id: Int,
    code_build_deadline: Float64,
    now_sec: Float64,
    mut code_drawer: CodeDrawer,
    mut out_toasts: List[Tuple[String, Int, Float32]],
) -> Tuple[Bool, Bool, Int]:
    """Polls async art tools and gameplay `.so` builds.
    Returns `(build_finished, should_reload_so, warn_count)`."""
    if len(art_jobs.jobs) > 0:
        var ended = art_jobs.poll_all()
        for jid in ended:
            var idx = art_jobs.find_index(jid)
            if idx >= 0:
                if art_jobs.jobs[idx].state != JOB_SUCCEEDED:
                    out_toasts.append(("Art tool exited: " + art_jobs.jobs[idx].output_text(), 2, Float32(4.0)))
                _ = art_jobs.jobs.pop(idx)
    if code_build_id < 0:
        return (False, False, 0)
    _ = code_build_jobs.poll_all()
    var idx = code_build_jobs.find_index(code_build_id)
    if idx >= 0 and code_build_jobs.jobs[idx].is_running():
        if now_sec < code_build_deadline:
            return (False, False, 0)
        _ = code_build_jobs.cancel(code_build_id)
        code_build_id = -1
        code_build_jobs = JobRunner()
        code_drawer.set_build_status(BUILD_STATUS_ERROR, code_drawer.build_generation, 1, 0, "Build timed out")
        out_toasts.append(("Gameplay build timed out", 2, Float32(3.0)))
        return (True, False, 0)
    var ok = idx >= 0 and code_build_jobs.jobs[idx].state == JOB_SUCCEEDED
    var diags = code_build_jobs.jobs[idx].diagnostics.copy() if idx >= 0 else List[CodeDiagnostic]()
    var output = code_build_jobs.jobs[idx].output_text() if idx >= 0 else String("")
    code_build_id = -1
    code_build_jobs = JobRunner()
    code_drawer.problems.replace_source(CODE_DIAG_SRC_BUILD, diags)
    var errs = 0
    var warns = 0
    var first_err = String()
    for k in range(len(diags)):
        if diags[k].severity == CODE_DIAG_ERROR:
            errs += 1
            if first_err.byte_length() == 0:
                first_err = _ai_basename(diags[k].path) + ":" + String(diags[k].line) + " " + diags[k].message
        elif diags[k].severity == CODE_DIAG_WARNING:
            warns += 1
    var gen = code_drawer.build_generation
    if not ok:
        code_drawer.set_build_status(BUILD_STATUS_ERROR, gen, max(1, errs), warns)
        code_drawer.problems_open = True
        var detail = first_err
        if detail.byte_length() == 0:
            detail = String(output.strip()) if output.byte_length() < 160 else String("see Problems")
        out_toasts.append(("Build failed: " + detail, 2, Float32(4.0)))
        return (True, False, warns)
    return (True, True, warns)
