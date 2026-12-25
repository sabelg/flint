"""MCP v2 animation / rigging tools (`flint.devtools.mcp_anim`), dispatched from `McpServerV2`.

  - `anim.auto_rig`       Make-It-Animatable (`mia`) or UniRig (`unirig`) on a GLB; `async` runs it on
                          a worker thread (poll `anim.job_status`), so Studio keeps drawing.
  - `anim.job_status`     State / result of an async job (the output GLB is written, with undo, here).
  - `anim.inspect_rig`    Joints, vertices per joint, joints outside the mesh, left / right asymmetry.
  - `anim.move_joint`     Move a joint (rest pose), inverse binds rebuilt, optional UniRig re-skin.
  - `anim.rotate_joint`   Turn a joint (rest pose) about a world axis / by a quaternion / to a local
                          rotation, children kept or carried, inverse binds rebuilt.
  - `anim.edit_weights`   smooth / set / add / mirror / prune / normalize on a selection.
  - `anim.retarget_clip`  BVH onto a humanoid rig (mixamorig, UniRig, Mixamo without prefix, UE
                          mannequin, Rigify, VRM; root motion kept or in place), role map, foot metrics.
  - `anim.preview_clip`   CPU-rendered PNG frames + contact sheet of a clip (or the rest pose).
  - `anim.attach_prop`    A prop GLB under a `SOCKET_<name>` node on a bone.
  - `anim.list_sockets`   The model's sockets as `ManifestSocket`s.

Every path goes through `sanitize_output_path` (inside `workspace_root`); model folders may also
come from `$FLINT_MIA_DIR` / `$MIA_DIR` and `$FLINT_UNIRIG_DIR` / `$UNIRIG_DIR`. Every write is a
`TX_FILE_EDIT` on the Studio undo stack (`studio.undo_redo` undoes agent and panel edits alike);
results carry `revision` (`FlintStudioState.rig_revision`). The model work is in
`flint.studio.rig_ops`, the same functions the Studio Rig panel calls.
"""
from std.collections import Optional
from std.ffi import external_call
from std.sys.info import CompilationTarget
from std.os import getenv
from std.time import perf_counter_ns
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.assets.model import NativeModel
from flint.core.math import Quat, Vec3
from flint.devtools.mcp_transport import _sanitize_workspace_path, sanitize_output_path
from flint.ml.make_it_animatable import MakeItAnimatable
from flint.ml.unirig_rig import UniRig
from flint.ml.unirig_skin import UniRigSkin
from flint.platform.os import file_size, read_bytes
from flint.studio.rig_bridge import (
    bridge_encode_glb,
    bridge_load_glb,
    bridge_mia_load,
    bridge_mia_rig,
    bridge_unirig_load,
    bridge_unirig_rig,
    bridge_unirig_skinner_load,
)
from flint.studio.rig_ops import (
    SEL_ALL,
    SEL_BOX,
    SEL_DOMINANT,
    SEL_IDS,
    SEL_SPHERE,
    WeightEdit,
    attach_prop,
    count_unweighted,
    edit_weights,
    find_animation,
    fmt_vec3_json,
    inspect_rig_json,
    list_sockets_json,
    joint_world_rotation,
    move_joint,
    render_preview,
    rotate_joint,
    reskin_with_skinner,
    retarget_into,
    rig_commit,
    rig_load,
    rig_skeleton,
    rig_skin_index,
    stretch_probe,
    weight_op_from_name,
    point_inside_mesh,
    gather_skinned,
)
from flint.studio.studio_app import FlintStudioState

comptime ANIM_JOB_RUNNING: Int = 0
comptime ANIM_JOB_DONE: Int = 1
comptime ANIM_JOB_COLLECTED: Int = 2
comptime ANIM_MAX_JOBS: Int = 4


def is_anim_tool(name: String) -> Bool:
    for t in [
        "anim.auto_rig", "anim.job_status", "anim.inspect_rig", "anim.move_joint", "anim.rotate_joint",
        "anim.edit_weights", "anim.retarget_clip", "anim.preview_clip", "anim.attach_prop", "anim.list_sockets",
    ]:
        if name == t:
            return True
    return False


def anim_tools_list_json() -> String:
    """The `anim.*` descriptors, each preceded by a comma (appended to `tools/list`)."""
    return (
        String(',{"name":"anim.auto_rig","description":"Auto-rigs a GLB inside workspace_root with Make-It-Animatable (method mia: 52 mixamorig joints, pose t bakes the predicted T-pose) or UniRig (method unirig) and writes output_glb (undoable). Returns joints, meshes, unweighted_verts, max_stretch and warnings. async=true runs on a worker thread: poll anim.job_status. model_dir inside workspace_root or $FLINT_MIA_DIR/$MIA_DIR, $FLINT_UNIRIG_DIR/$UNIRIG_DIR.","inputSchema":{"type":"object","required":["input_glb","output_glb"],"properties":{"input_glb":{"type":"string"},"output_glb":{"type":"string"},"method":{"type":"string","enum":["mia","unirig"]},"pose":{"type":"string","enum":["t","input"]},"seed":{"type":"integer"},"model_dir":{"type":"string"},"use_gpu":{"type":"boolean"},"async":{"type":"boolean"}}}}')
        + ',{"name":"anim.job_status","description":"State of an async anim job (running or done); when done the result is returned and the output GLB is written (undoable).","inputSchema":{"type":"object","required":["job_id"],"properties":{"job_id":{"type":"integer"}}}}'
        + ',{"name":"anim.inspect_rig","description":"Inspects a skinned GLB: joints (name, parent, rest world pos, dominant vertex count, inside mesh), unweighted vertices, joints outside the mesh and left/right asymmetry about the root x plane.","inputSchema":{"type":"object","required":["glb"],"properties":{"glb":{"type":"string"}}}}'
        + ',{"name":"anim.move_joint","description":"Moves a joint of a skinned GLB in the rest pose to world_pos (or by delta), keeping children in place or carrying them, rebuilds inverse binds (mesh unchanged at rest) and optionally re-skins with the UniRig skinner for the new joints. Writes output_glb (default: glb), undoable.","inputSchema":{"type":"object","required":["glb","joint"],"properties":{"glb":{"type":"string"},"joint":{"type":"string"},"world_pos":{"type":"array"},"delta":{"type":"array"},"keep_children":{"type":"boolean"},"reskin":{"type":"boolean"},"model_dir":{"type":"string"},"seed":{"type":"integer"},"output_glb":{"type":"string"}}}}'
        + ',{"name":"anim.rotate_joint","description":"Rotates a joint of a skinned GLB in the rest pose: axis [x,y,z] + angle_deg (world axis through the joint), delta [x,y,z,w] (world-space quaternion) or local_rotation [x,y,z,w] (absolute local rest rotation). keep_children true (default) leaves the children where they are (only the joint frame turns, e.g. a bone-roll fix); false swings the chain with it. Rotation keys keep their motion relative to the rest pose; inverse binds are rebuilt (mesh unchanged at rest). Writes output_glb (default: glb), undoable.","inputSchema":{"type":"object","required":["glb","joint"],"properties":{"glb":{"type":"string"},"joint":{"type":"string"},"axis":{"type":"array"},"angle_deg":{"type":"number"},"delta":{"type":"array"},"local_rotation":{"type":"array"},"keep_children":{"type":"boolean"},"output_glb":{"type":"string"}}}}'
        + ',{"name":"anim.edit_weights","description":"Edits skin weights: op smooth|set|add|mirror|prune|normalize on a selection {kind: all|sphere|box|ids|dominant_joint, center, radius, falloff, min, max, ids, joint}; strength (set target, add amount, smooth blend, prune threshold), iterations, from_side left|right for mirror. Returns changed count and edge stretch before/after (skinning.edge_stretch). Writes output_glb (default: glb), undoable.","inputSchema":{"type":"object","required":["glb","op"],"properties":{"glb":{"type":"string"},"op":{"type":"string","enum":["smooth","set","add","mirror","prune","normalize"]},"joint":{"type":"string"},"selection":{"type":"object"},"strength":{"type":"number"},"iterations":{"type":"integer"},"from_side":{"type":"string"},"output_glb":{"type":"string"}}}}'
        + ',{"name":"anim.retarget_clip","description":"Retargets a BVH clip (SOMA/MotionBricks/GEM-X or Mixamo-named) onto a humanoid rig GLB as animation name: mixamorig, UniRig bone_N, Mixamo without prefix, UE mannequin, Rigify DEF-, VRM/VRoid (roles from name tables, then topology; A-pose rests aligned; foot locking). root_motion keep|in_place. Returns frames, duration, role_map (style, joint and method per role), quality (IK skate, planted slide, jerk, knee jumps, lock phases), foot slide and floor penetration. Writes output_glb (default: rig_glb), undoable.","inputSchema":{"type":"object","required":["rig_glb","clip"],"properties":{"rig_glb":{"type":"string"},"clip":{"type":"string"},"name":{"type":"string"},"root_motion":{"type":"string","enum":["keep","in_place"]},"output_glb":{"type":"string"}}}}'
        + ',{"name":"anim.preview_clip","description":"Renders a GLB clip (animation name or index; none: rest pose) with the CPU skin + rasteriser into PNG frames and a contact sheet in out_dir, at times[] or fps over the clip. Optional skeleton overlay and heatmap_joint weight view.","inputSchema":{"type":"object","required":["glb","out_dir"],"properties":{"glb":{"type":"string"},"animation":{"type":"string"},"times":{"type":"array"},"fps":{"type":"number"},"size":{"type":"integer"},"yaw":{"type":"number"},"pitch":{"type":"number"},"out_dir":{"type":"string"},"skeleton":{"type":"boolean"},"heatmap_joint":{"type":"string"}}}}'
        + ',{"name":"anim.attach_prop","description":"Attaches a prop GLB to a bone: the prop meshes become children of a SOCKET_<socket> node at offset {pos, rot (quat xyzw), scale} in the bone frame. Returns the socket (ManifestSocket). Writes output_glb (default: rig_glb), undoable.","inputSchema":{"type":"object","required":["rig_glb","prop_glb","bone"],"properties":{"rig_glb":{"type":"string"},"prop_glb":{"type":"string"},"bone":{"type":"string"},"socket":{"type":"string"},"offset":{"type":"object"},"output_glb":{"type":"string"}}}}'
        + ',{"name":"anim.list_sockets","description":"Lists the SOCKET_* nodes of a GLB as ManifestSockets (name, bone, local matrix, world pos, prop nodes).","inputSchema":{"type":"object","required":["glb"],"properties":{"glb":{"type":"string"}}}}'
    )


# ============================================================================
# JSON argument helpers
# ============================================================================

def _arg_vec3(doc: JsonDocument, node: Int) -> Tuple[Bool, Vec3]:
    if node < 0 or doc.nodes[node].kind != 4 or doc.array_size(node) != 3:
        return (False, Vec3())
    var c = List[Float32]()
    for i in range(3):
        var e = doc.at(node, i)
        if doc.nodes[e].kind != 2:
            return (False, Vec3())
        c.append(Float32(doc.nodes[e].number))
    return (True, Vec3(c[0], c[1], c[2]))


def _arg_quat(doc: JsonDocument, node: Int) -> Tuple[Bool, Quat]:
    if node < 0 or doc.nodes[node].kind != 4 or doc.array_size(node) != 4:
        return (False, Quat())
    var c = List[Float32]()
    for i in range(4):
        var e = doc.at(node, i)
        if doc.nodes[e].kind != 2:
            return (False, Quat())
        c.append(Float32(doc.nodes[e].number))
    return (True, Quat(c[0], c[1], c[2], c[3]).normalized())


def _fmt_quat_json(q: Quat) -> String:
    return "[" + String(Float64(q.x)) + "," + String(Float64(q.y)) + "," + String(Float64(q.z)) + "," + String(Float64(q.w)) + "]"


def _arg_numbers(doc: JsonDocument, node: Int) -> List[Float64]:
    var out = List[Float64]()
    if node < 0 or doc.nodes[node].kind != 4:
        return out^
    for i in range(doc.array_size(node)):
        var e = doc.at(node, i)
        if doc.nodes[e].kind == 2:
            out.append(doc.nodes[e].number)
    return out^


def _err(msg: String) -> Tuple[Bool, String]:
    return (True, '{"ok":false,"error":' + json_quote(msg) + "}")


def _model_dir(workspace_root: String, raw: String, env_a: String, env_b: String) raises -> String:
    if raw.byte_length() > 0:
        return _sanitize_workspace_path(workspace_root, raw, allow_root_dir=False)
    # libc getenv (not /proc/self/environ) so a host that setenv()s at runtime is honoured
    var d = getenv(env_a)
    if d.byte_length() == 0:
        d = getenv(env_b)
    return d


# ============================================================================
# Auto-rig report & async jobs
# ============================================================================

def rig_report_json(mut rigged: NativeModel) -> String:
    """`joints`, meshes, unweighted_verts, max_stretch (+ stretched edges) and warnings for a freshly
    rigged model."""
    var sk = rig_skeleton(rigged)
    var skin = rig_skin_index(rigged)
    var unweighted = count_unweighted(rigged, skin)
    var st = stretch_probe(rigged)
    var warnings = String("[")
    var nw = 0
    if sk.count() == 0:
        warnings += json_quote("no skin")
        nw += 1
    if unweighted > 0:
        if nw > 0:
            warnings += ","
        warnings += json_quote(String(unweighted) + " vertices have no weight")
        nw += 1
    if st.worst > 2.0:
        if nw > 0:
            warnings += ","
        warnings += json_quote("edges stretch to " + String(Float64(st.worst)) + "x in the test poses (" + String(st.stretched) + " over 2x)")
        nw += 1
    var outside = 0
    if sk.count() > 0:
        var set = gather_skinned(rigged, sk.skin)
        if len(set.faces) > 0 and len(set.faces) // 3 <= 400000:
            for j in range(sk.count()):
                if not point_inside_mesh(set, sk.world[j]):
                    outside += 1
    if outside > 0:
        if nw > 0:
            warnings += ","
        warnings += json_quote(String(outside) + " joints lie outside the mesh (anim.inspect_rig lists them)")
        nw += 1
    warnings += "]"
    var meshes = 0
    for m in range(len(rigged.meshes)):
        if rigged.meshes[m].vertex_count() > 0:
            meshes += 1
    return (
        '"joints":' + String(sk.count()) + ',"meshes":' + String(meshes) + ',"unweighted_verts":' + String(unweighted)
        + ',"max_stretch":' + String(Float64(st.worst)) + ',"stretched_edges":' + String(st.stretched)
        + ',"joints_outside_mesh":' + String(outside) + ',"warnings":' + warnings
    )


struct AutoRigWork(Copyable, Movable):
    """One auto-rig request and its result; lives in its own `List` so its address stays put
    while the worker thread fills it in."""
    var input: String
    var output: String
    var method: String
    var rest: Bool
    var seed: UInt64
    var model_dir: String
    var gpu: Bool
    var done: Int
    var is_error: Bool
    var result: String
    var glb: List[UInt8]
    var seconds: Float64

    def __init__(out self):
        self.input = String()
        self.output = String()
        self.method = String("mia")
        self.rest = True
        self.seed = 0
        self.model_dir = String()
        self.gpu = True
        self.done = 0
        self.is_error = False
        self.result = String()
        self.glb = List[UInt8]()
        self.seconds = 0


def _run_auto_rig(mut w: AutoRigWork):
    """Loads, rigs and reports; fills `w.glb` (encoded output) and `w.result` (JSON members)."""
    var t0 = perf_counter_ns()
    try:
        var src = bridge_load_glb(w.input)
        if len(src.meshes) == 0:
            raise Error("no meshes in " + w.input)
        var rigged: NativeModel
        if w.method == "unirig":
            var ur = bridge_unirig_load(w.model_dir, w.gpu)
            rigged = bridge_unirig_rig(ur, src, w.seed)
        else:
            var mia = bridge_mia_load(w.model_dir, w.gpu)
            rigged = bridge_mia_rig(mia, src, w.rest, w.seed)
        w.result = rig_report_json(rigged)
        w.glb = bridge_encode_glb(rigged)
        w.is_error = False
    except e:
        w.is_error = True
        w.result = '"error":' + json_quote(String(e))
    w.seconds = Float64(perf_counter_ns() - t0) / 1e9


def _auto_rig_thread(argument: Int) abi("C") -> Int:
    ref w = Pointer[AutoRigWork, origin=MutAnyOrigin](unsafe_from_address=argument)[unsafe_offset=0]
    _run_auto_rig(w)
    w.done = 1
    return 0


struct AnimToolState(Movable):
    """Cached networks and async jobs of the `anim.*` tools."""
    var mia: Optional[MakeItAnimatable]
    var mia_dir: String
    var unirig: Optional[UniRig]
    var unirig_dir: String
    var skinner: Optional[UniRigSkin]
    var skinner_dir: String
    var jobs: List[List[AutoRigWork]]
    var job_ids: List[Int]
    var job_state: List[Int]
    var job_threads: List[UInt64]
    var next_job_id: Int

    def __init__(out self):
        self.mia = None
        self.mia_dir = String()
        self.unirig = None
        self.unirig_dir = String()
        self.skinner = None
        self.skinner_dir = String()
        self.jobs = List[List[AutoRigWork]]()
        self.job_ids = List[Int]()
        self.job_state = List[Int]()
        self.job_threads = List[UInt64]()
        self.next_job_id = 1

    def running_jobs(self) -> Int:
        var n = 0
        for s in self.job_state:
            if s == ANIM_JOB_RUNNING:
                n += 1
        return n

    def start_job(mut self, var w: AutoRigWork) -> Int:
        """Starts `w` on a 64 MiB-stack pthread (Linux) or inline fallback (non-Linux); -1 on failure."""
        var holder = List[AutoRigWork]()
        holder.append(w^)
        var handle = UInt64(0)
        var arg = Int(holder.unsafe_ptr())
        var rc = Int32(0)
        comptime if CompilationTarget.is_linux():
            var attribute_words = List[UInt64](length=8, fill=0)  # pthread_attr_t: 56 bytes
            var attributes = Int(attribute_words.unsafe_ptr())
            _ = external_call["pthread_attr_init", Int32](attributes)
            _ = external_call["pthread_attr_setstacksize", Int32](attributes, UInt64(64 * 1024 * 1024))
            rc = external_call["pthread_create", Int32](Pointer(to=handle), attributes, _auto_rig_thread, arg)
            _ = external_call["pthread_attr_destroy", Int32](attributes)
            _ = len(attribute_words)
        else:
            _ = _auto_rig_thread(arg)
        if rc != 0:
            return -1
        var id = self.next_job_id
        self.next_job_id += 1
        self.jobs.append(holder^)
        self.job_ids.append(id)
        self.job_state.append(ANIM_JOB_RUNNING)
        self.job_threads.append(handle)
        return id

    def find_job(self, id: Int) -> Int:
        for i in range(len(self.job_ids)):
            if self.job_ids[i] == id:
                return i
        return -1

    def poll(mut self, mut studio: FlintStudioState):
        """Joins finished worker threads and commits their GLBs (UI thread; undoable)."""
        for i in range(len(self.jobs)):
            if self.job_state[i] != ANIM_JOB_RUNNING:
                continue
            var done = self.jobs[i][0].done
            if done == 0:
                continue
            comptime if CompilationTarget.is_linux():
                if self.job_threads[i] != UInt64(0):
                    _ = external_call["pthread_join", Int32](self.job_threads[i], Int(0))
            self.job_state[i] = ANIM_JOB_DONE
            if not self.jobs[i][0].is_error:
                var existed = file_size(self.jobs[i][0].output) >= 0
                var before = read_bytes(self.jobs[i][0].output) if existed else List[UInt8]()
                var data = self.jobs[i][0].glb.copy()
                self.jobs[i][0].glb = List[UInt8]()
                if not studio.record_file_edit(self.jobs[i][0].output, before^, data^, existed, "anim.auto_rig"):
                    self.jobs[i][0].is_error = True
                    self.jobs[i][0].result = '"error":' + json_quote("cannot write " + self.jobs[i][0].output)

    def job_json(self, i: Int, revision: Int) -> String:
        ref w = self.jobs[i][0]
        var state = "running" if self.job_state[i] == ANIM_JOB_RUNNING else "done"
        var body = '{"ok":' + ("false" if (w.is_error and self.job_state[i] != ANIM_JOB_RUNNING) else "true")
        body += ',"job_id":' + String(self.job_ids[i]) + ',"state":' + json_quote(state)
        if self.job_state[i] != ANIM_JOB_RUNNING:
            body += "," + w.result + ',"output_glb":' + json_quote(w.output) + ',"method":' + json_quote(w.method)
            body += ',"seconds":' + String(w.seconds)
        body += ',"revision":' + String(revision) + "}"
        return body

    def shutdown(mut self):
        """Waits for running workers (their work records must outlive them)."""
        for i in range(len(self.jobs)):
            if self.job_state[i] == ANIM_JOB_RUNNING:
                comptime if CompilationTarget.is_linux():
                    if self.job_threads[i] != UInt64(0):
                        _ = external_call["pthread_join", Int32](self.job_threads[i], Int(0))
                self.job_state[i] = ANIM_JOB_DONE


# ============================================================================
# Dispatch
# ============================================================================

def _revision_tail(studio: FlintStudioState) -> String:
    return ',"revision":' + String(studio.rig_revision)


def dispatch_anim_tool(
    mut st: AnimToolState,
    workspace_root: String,
    tool_name: String,
    doc: JsonDocument,
    args_node: Int,
    mut studio: FlintStudioState,
) -> Tuple[Bool, String]:
    st.poll(studio)
    try:
        return _dispatch(st, workspace_root, tool_name, doc, args_node, studio)
    except e:
        return _err(String(e))


def _dispatch(
    mut st: AnimToolState,
    ws: String,
    tool_name: String,
    doc: JsonDocument,
    args: Int,
    mut studio: FlintStudioState,
) raises -> Tuple[Bool, String]:
    if tool_name == "anim.job_status":
        var id = doc.integer(doc.object_get(args, "job_id"), -1)
        var i = st.find_job(id)
        if i < 0:
            return _err("no job " + String(id))
        return (False, st.job_json(i, studio.rig_revision))

    if tool_name == "anim.auto_rig":
        var w = AutoRigWork()
        w.input = sanitize_output_path(ws, doc.text(doc.object_get(args, "input_glb"), ""))
        w.output = sanitize_output_path(ws, doc.text(doc.object_get(args, "output_glb"), ""))
        w.method = doc.text(doc.object_get(args, "method"), "mia")
        if w.method != "mia" and w.method != "unirig":
            return _err("method must be mia or unirig")
        var pose = doc.text(doc.object_get(args, "pose"), "t")
        if pose != "t" and pose != "input":
            return _err("pose must be t or input")
        w.rest = pose == "t"
        w.seed = UInt64(max(0, doc.integer(doc.object_get(args, "seed"), 0)))
        w.gpu = doc.boolean(doc.object_get(args, "use_gpu"), True)
        var raw_dir = doc.text(doc.object_get(args, "model_dir"), "")
        if w.method == "mia":
            w.model_dir = _model_dir(ws, raw_dir, "FLINT_MIA_DIR", "MIA_DIR")
        else:
            w.model_dir = _model_dir(ws, raw_dir, "FLINT_UNIRIG_DIR", "UNIRIG_DIR")
        if w.model_dir.byte_length() == 0:
            return _err("no model folder: pass model_dir inside workspace_root or set $FLINT_MIA_DIR / $FLINT_UNIRIG_DIR")
        if file_size(w.input) <= 0:
            return _err("cannot read " + w.input)
        if doc.boolean(doc.object_get(args, "async"), False):
            if st.running_jobs() >= ANIM_MAX_JOBS:
                return _err("too many anim jobs in flight; poll anim.job_status first")
            var id = st.start_job(w^)
            if id < 0:
                return _err("cannot start a worker thread")
            return (False, '{"ok":true,"pending":true,"job_id":' + String(id) + _revision_tail(studio) + "}")
        # synchronous: reuse the cached networks
        var t0 = perf_counter_ns()
        var src = bridge_load_glb(w.input)
        if len(src.meshes) == 0:
            return _err("no meshes in " + w.input)
        var rigged: NativeModel
        if w.method == "unirig":
            if not st.unirig or st.unirig_dir != w.model_dir:
                st.unirig = None
                st.unirig = bridge_unirig_load(w.model_dir, w.gpu)
                st.unirig_dir = w.model_dir
            rigged = bridge_unirig_rig(st.unirig.value(), src, w.seed)
        else:
            if not st.mia or st.mia_dir != w.model_dir:
                st.mia = None
                st.mia = bridge_mia_load(w.model_dir, w.gpu)
                st.mia_dir = w.model_dir
            rigged = bridge_mia_rig(st.mia.value(), src, w.rest, w.seed)
        var report = rig_report_json(rigged)
        var rev = rig_commit(studio, w.output, rigged, "anim.auto_rig")
        return (
            False,
            '{"ok":true,' + report + ',"output_glb":' + json_quote(w.output) + ',"method":' + json_quote(w.method)
            + ',"seconds":' + String(Float64(perf_counter_ns() - t0) / 1e9) + ',"revision":' + String(rev) + "}",
        )

    if tool_name == "anim.inspect_rig":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var model = rig_load(path)
        var js = inspect_rig_json(model)
        if not js.startswith('{"ok":true'):
            return (True, js)
        return (False, String(js[byte = 0 : js.byte_length() - 1]) + _revision_tail(studio) + "}")

    if tool_name == "anim.list_sockets":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var model = rig_load(path)
        var js = list_sockets_json(model)
        return (False, String(js[byte = 0 : js.byte_length() - 1]) + _revision_tail(studio) + "}")

    if tool_name == "anim.move_joint":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var raw_out = doc.text(doc.object_get(args, "output_glb"), "")
        var out = sanitize_output_path(ws, raw_out) if raw_out.byte_length() > 0 else path
        var joint = doc.text(doc.object_get(args, "joint"), "")
        var model = rig_load(path)
        var sk = rig_skeleton(model)
        var j = sk.find(joint)
        if j < 0:
            return _err("no joint named " + joint)
        var wp = _arg_vec3(doc, doc.object_get(args, "world_pos"))
        var dp = _arg_vec3(doc, doc.object_get(args, "delta"))
        if not wp[0] and not dp[0]:
            return _err("pass world_pos or delta as [x,y,z]")
        var target = wp[1] if wp[0] else sk.world[j] + dp[1]
        var keep = doc.boolean(doc.object_get(args, "keep_children"), True)
        var old = move_joint(model, sk.names[j], target, keep)
        var reskinned = 0
        if doc.boolean(doc.object_get(args, "reskin"), False):
            var dir = _model_dir(ws, doc.text(doc.object_get(args, "model_dir"), ""), "FLINT_UNIRIG_DIR", "UNIRIG_DIR")
            if dir.byte_length() == 0:
                return _err("reskin needs the UniRig folder: model_dir or $FLINT_UNIRIG_DIR")
            if not st.skinner or st.skinner_dir != dir:
                st.skinner = None
                st.skinner = bridge_unirig_skinner_load(dir, True)
                st.skinner_dir = dir
            reskinned = reskin_with_skinner(model, st.skinner.value(), UInt64(max(0, doc.integer(doc.object_get(args, "seed"), 0))))
        var stretch = stretch_probe(model)
        var rev = rig_commit(studio, out, model, "anim.move_joint " + sk.names[j])
        return (
            False,
            '{"ok":true,"joint":' + json_quote(sk.names[j]) + ',"from":' + fmt_vec3_json(old) + ',"to":' + fmt_vec3_json(target)
            + ',"keep_children":' + ("true" if keep else "false") + ',"inverse_binds_rebuilt":' + String(len(model.skins[sk.skin].joints))
            + ',"reskinned_verts":' + String(reskinned) + ',"stretch":' + stretch.json()
            + ',"output_glb":' + json_quote(out) + ',"revision":' + String(rev) + "}",
        )

    if tool_name == "anim.rotate_joint":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var raw_out = doc.text(doc.object_get(args, "output_glb"), "")
        var out = sanitize_output_path(ws, raw_out) if raw_out.byte_length() > 0 else path
        var joint = doc.text(doc.object_get(args, "joint"), "")
        var model = rig_load(path)
        var sk = rig_skeleton(model)
        var j = sk.find(joint)
        if j < 0:
            return _err("no joint named " + joint)
        var node = sk.nodes[j]
        var old_local = model.nodes[node].base_rotation
        var rg = joint_world_rotation(model, sk.names[j])
        var delta: Quat
        var ax = _arg_vec3(doc, doc.object_get(args, "axis"))
        var dq = _arg_quat(doc, doc.object_get(args, "delta"))
        var lr = _arg_quat(doc, doc.object_get(args, "local_rotation"))
        if ax[0]:
            if ax[1].length() < Float32(1e-6):
                return _err("axis must be non-zero")
            var deg = doc.number(doc.object_get(args, "angle_deg"), 0.0)
            delta = Quat.from_axis_angle(ax[1].normalized(), Float32(deg * 0.017453292519943295))
        elif dq[0]:
            delta = dq[1]
        elif lr[0]:
            # local R1 = R0 * L  ->  world delta = Rg * L * Rg^-1
            var l = old_local.inverse().multiply(lr[1])
            delta = rg.multiply(l).multiply(rg.inverse()).normalized()
        else:
            return _err("pass axis + angle_deg, delta [x,y,z,w] or local_rotation [x,y,z,w]")
        var keep = doc.boolean(doc.object_get(args, "keep_children"), True)
        var new_local = rotate_joint(model, sk.names[j], delta, keep)
        var new_world = joint_world_rotation(model, sk.names[j])
        var stretch = stretch_probe(model)
        var rev = rig_commit(studio, out, model, "anim.rotate_joint " + sk.names[j])
        return (
            False,
            '{"ok":true,"joint":' + json_quote(sk.names[j]) + ',"from":' + _fmt_quat_json(old_local) + ',"to":' + _fmt_quat_json(new_local)
            + ',"world_rotation":' + _fmt_quat_json(new_world) + ',"keep_children":' + ("true" if keep else "false")
            + ',"inverse_binds_rebuilt":' + String(len(model.skins[sk.skin].joints)) + ',"stretch":' + stretch.json()
            + ',"output_glb":' + json_quote(out) + ',"revision":' + String(rev) + "}",
        )

    if tool_name == "anim.edit_weights":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var raw_out = doc.text(doc.object_get(args, "output_glb"), "")
        var out = sanitize_output_path(ws, raw_out) if raw_out.byte_length() > 0 else path
        var e = WeightEdit()
        var op_name = doc.text(doc.object_get(args, "op"), "")
        e.op = weight_op_from_name(op_name)
        if e.op < 0:
            return _err("op must be smooth, set, add, mirror, prune or normalize")
        e.joint = doc.text(doc.object_get(args, "joint"), "")
        var default_strength = 0.01 if op_name == "prune" else 0.5
        e.strength = Float32(doc.number(doc.object_get(args, "strength"), default_strength))
        e.iterations = doc.integer(doc.object_get(args, "iterations"), 1)
        e.from_left = doc.text(doc.object_get(args, "from_side"), "left") != "right"
        var sel = doc.object_get(args, "selection")
        if sel >= 0 and doc.nodes[sel].kind == 5:
            var kind = doc.text(doc.object_get(sel, "kind"), "all")
            if kind == "sphere":
                e.selection = SEL_SPHERE
                var c = _arg_vec3(doc, doc.object_get(sel, "center"))
                if not c[0]:
                    return _err("sphere selection needs center [x,y,z]")
                e.center = c[1]
                e.radius = Float32(doc.number(doc.object_get(sel, "radius"), 0.1))
                e.falloff = doc.boolean(doc.object_get(sel, "falloff"), True)
            elif kind == "box":
                e.selection = SEL_BOX
                var lo = _arg_vec3(doc, doc.object_get(sel, "min"))
                var hi = _arg_vec3(doc, doc.object_get(sel, "max"))
                if not lo[0] or not hi[0]:
                    return _err("box selection needs min and max [x,y,z]")
                e.box_min = lo[1]
                e.box_max = hi[1]
            elif kind == "ids":
                e.selection = SEL_IDS
                for x in _arg_numbers(doc, doc.object_get(sel, "ids")):
                    e.ids.append(Int(x))
            elif kind == "dominant_joint":
                e.selection = SEL_DOMINANT
                e.dominant_joint = doc.text(doc.object_get(sel, "joint"), e.joint)
            elif kind != "all":
                return _err("selection.kind must be all, sphere, box, ids or dominant_joint")
        var model = rig_load(path)
        var rep = edit_weights(model, e)
        var rev = rig_commit(studio, out, model, "anim.edit_weights " + op_name)
        return (
            False,
            '{"ok":true,"op":' + json_quote(op_name) + ',"selected":' + String(rep.selected) + ',"changed":' + String(rep.changed)
            + ',"stretch_before":' + rep.before.json() + ',"stretch_after":' + rep.after.json()
            + ',"output_glb":' + json_quote(out) + ',"revision":' + String(rev) + "}",
        )

    if tool_name == "anim.retarget_clip":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "rig_glb"), ""))
        var clip = sanitize_output_path(ws, doc.text(doc.object_get(args, "clip"), ""))
        var raw_out = doc.text(doc.object_get(args, "output_glb"), "")
        var out = sanitize_output_path(ws, raw_out) if raw_out.byte_length() > 0 else path
        var name = doc.text(doc.object_get(args, "name"), "retargeted")
        var rm = doc.text(doc.object_get(args, "root_motion"), "keep")
        if rm != "keep" and rm != "in_place":
            return _err("root_motion must be keep or in_place")
        var model = rig_load(path)
        var rep = retarget_into(model, clip, name, rm == "in_place")
        var rev = rig_commit(studio, out, model, "anim.retarget_clip " + name)
        var feet = String("null")
        if rep.feet_found:
            feet = (
                '{"foot_slide_cm":' + String(Float64(rep.foot_slide_cm)) + ',"contact_steps":' + String(rep.contact_frames)
                + ',"penetration_cm":' + String(Float64(rep.penetration_cm)) + "}"
            )
        return (
            False,
            '{"ok":true,"name":' + json_quote(name) + ',"animation":' + String(rep.animation) + ',"frames":' + String(rep.frames)
            + ',"duration":' + String(Float64(rep.duration)) + ',"root_motion":' + json_quote(rm) + ',"feet":' + feet
            + ',"role_map":' + (rep.role_map if rep.role_map.byte_length() > 0 else String("null"))
            + ',"quality":' + rep.quality_json()
            + ',"animations":' + String(len(model.animations)) + ',"output_glb":' + json_quote(out) + ',"revision":' + String(rev) + "}",
        )

    if tool_name == "anim.preview_clip":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "glb"), ""))
        var out_dir = sanitize_output_path(ws, doc.text(doc.object_get(args, "out_dir"), ""))
        var model = rig_load(path)
        var anim_node = doc.object_get(args, "animation")
        var anim = -1
        if anim_node >= 0 and doc.nodes[anim_node].kind == 2:
            anim = Int(doc.nodes[anim_node].number)
            if anim < 0 or anim >= len(model.animations):
                return _err("animation index out of range")
        elif anim_node >= 0 and doc.nodes[anim_node].kind == 3:
            anim = find_animation(model, doc.text(anim_node))
            if anim < 0:
                return _err("no animation named " + doc.text(anim_node))
        elif len(model.animations) > 0:
            anim = 0
        var times = List[Float32]()
        var duration = model.animations[anim].duration if anim >= 0 else Float32(0)
        if anim >= 0:
            var given = _arg_numbers(doc, doc.object_get(args, "times"))
            if len(given) > 0:
                for t in given:
                    times.append(Float32(max(0.0, min(Float64(duration), t))))
            else:
                var fps = doc.number(doc.object_get(args, "fps"), 0.0)
                var count = 8
                if fps > 0:
                    count = Int(Float64(duration) * fps) + 1
                count = max(1, min(240, count))
                for i in range(count):
                    times.append(duration * Float32(i) / Float32(max(1, count - 1)) if count > 1 else Float32(0))
        var size = max(32, min(2048, doc.integer(doc.object_get(args, "size"), 384)))
        var yaw = Float32(doc.number(doc.object_get(args, "yaw"), 0.0))
        var pitch = Float32(doc.number(doc.object_get(args, "pitch"), 8.0))
        var skel = doc.boolean(doc.object_get(args, "skeleton"), True)
        var heat = -1
        var heat_name = doc.text(doc.object_get(args, "heatmap_joint"), "")
        if heat_name.byte_length() > 0:
            var sk = rig_skeleton(model)
            heat = sk.find(heat_name)
            if heat < 0:
                return _err("no joint named " + heat_name)
        var paths = render_preview(model, anim, times, size, yaw, out_dir, "frame", skel, heat, pitch)
        var arr = String("[")
        for i in range(len(paths)):
            if i > 0:
                arr += ","
            arr += json_quote(paths[i])
        arr += "]"
        var tarr = String("[")
        for i in range(len(times)):
            if i > 0:
                tarr += ","
            tarr += String(Float64(times[i]))
        tarr += "]"
        return (
            False,
            '{"ok":true,"animation":' + (json_quote(model.animations[anim].name) if anim >= 0 else String("null"))
            + ',"duration":' + String(Float64(duration)) + ',"times":' + tarr + ',"size":' + String(size)
            + ',"frames":' + arr + _revision_tail(studio) + "}",
        )

    if tool_name == "anim.attach_prop":
        var path = sanitize_output_path(ws, doc.text(doc.object_get(args, "rig_glb"), ""))
        var prop_path = sanitize_output_path(ws, doc.text(doc.object_get(args, "prop_glb"), ""))
        var raw_out = doc.text(doc.object_get(args, "output_glb"), "")
        var out = sanitize_output_path(ws, raw_out) if raw_out.byte_length() > 0 else path
        var bone = doc.text(doc.object_get(args, "bone"), "")
        var socket = doc.text(doc.object_get(args, "socket"), "prop")
        var pos = Vec3()
        var rot = Quat()
        var scl = Vec3(1, 1, 1)
        var off = doc.object_get(args, "offset")
        if off >= 0 and doc.nodes[off].kind == 5:
            var p = _arg_vec3(doc, doc.object_get(off, "pos"))
            if p[0]:
                pos = p[1]
            var r = _arg_quat(doc, doc.object_get(off, "rot"))
            if r[0]:
                rot = r[1]
            var s = _arg_vec3(doc, doc.object_get(off, "scale"))
            if s[0]:
                scl = s[1]
        var model = rig_load(path)
        var prop = rig_load(prop_path)
        var node = attach_prop(model, prop, bone, socket, pos, rot, scl)
        var rev = rig_commit(studio, out, model, "anim.attach_prop " + socket)
        var sockets = list_sockets_json(model)
        return (
            False,
            '{"ok":true,"socket_node":' + String(node) + ',"socket":' + json_quote(socket) + ',"bone":' + json_quote(bone)
            + ',"meshes":' + String(len(model.meshes)) + ',"list":' + sockets
            + ',"output_glb":' + json_quote(out) + ',"revision":' + String(rev) + "}",
        )

    return _err("unknown anim tool: " + tool_name)
