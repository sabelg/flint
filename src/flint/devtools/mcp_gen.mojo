"""MCP v2 text-to-character tools (`flint.devtools.mcp_gen`), dispatched from `McpServerV2`.

  - `gen.character`   A prompt to a textured, rigged, animated GLB (`flint.ml.gen_character`):
                      mesh -> texture -> rig -> clip. Runs on a worker thread by default
                      (`async`, poll `gen.job_status`); every stage is written as it finishes.
  - `gen.job_status`  State, current stage, progress and per-stage GLB / preview / seconds.
  - `gen.cancel`      Stops a job after the stage it is running.

Each finished stage is committed on the UI thread (`poll`, called every frame by the MCP socket
pump and on every `gen.*` call): the GLB is written as a `TX_FILE_EDIT` on the Studio undo stack
and shown in the viewport (`FlintStudioState.show_model`); rigged stages also open in the Rig
panel. Paths go through `sanitize_output_path`; model folders come from the arguments (inside
`workspace_root`) or `$FLINT_TRELLIS_DIR`, `$FLINT_MIA_DIR` / `$MIA_DIR` and
`$FLINT_ULTRATEX_ROOT` (the folder holding `flux-2-klein-base-9b.safetensors` and `ultratex/`).
"""
from std.atomic import Atomic
from std.ffi import external_call
from std.sys.info import CompilationTarget
from std.os import getenv
from std.time import perf_counter_ns
from flint.assets.json import JsonDocument
from flint.assets.json_write import json_quote
from flint.devtools.mcp_transport import _sanitize_workspace_path, sanitize_output_path
from flint.ml.gen_character import (
    GEN_STAGE_CLIP,
    GEN_STAGE_COUNT,
    GEN_STAGE_RIG,
    GenCharacterRequest,
    GenCharacterRun,
    gen_character_final_path,
    gen_character_plan,
    gen_character_stage_path,
    gen_character_validate,
    gen_stage_name,
)
from flint.platform.os import file_size, read_bytes, write_bytes
from flint.studio.rig_panel import rig_panel_open
from flint.studio.studio_app import FlintStudioState

comptime GEN_MAX_JOBS: Int = 2
comptime _W_PUBLISHED: Int = 0   # stages whose record is filled in
comptime _W_DONE: Int = 1        # the worker has returned
comptime _W_RUNNING: Int = 2     # plan index running now (-1: none)
comptime _W_STAGE_T0: Int = 3    # perf_counter_ns when that stage started
comptime _W_CANCEL: Int = 4      # set by gen.cancel
comptime _W_WORDS: Int = 5


def is_gen_tool(name: String) -> Bool:
    return name == "gen.character" or name == "gen.job_status" or name == "gen.cancel"


def gen_tools_list_json() -> String:
    """The `gen.*` descriptors, each preceded by a comma (appended to `tools/list`)."""
    return (
        String(',{"name":"gen.character","description":"Text to animated character: TRELLIS Text XL mesh with Gaussian colours (stage mesh), Gaussian-baked texture or UltraTex PBR with ultratex=true (stage texture), Make-It-Animatable T-pose rig (stage rig), and a BVH clip retargeted onto it (stage clip, when clip is given). Writes <out_dir>/<name>_mesh.glb, _texture.glb, _rig.glb and the final <name>.glb (each undoable, each shown in the viewport as it lands) plus <name>_<stage>_preview.png contact sheets and <name>_preview.png. async (default true) returns a job_id: poll gen.job_status. Model folders: trellis_dir, mia_dir, ultratex_root inside workspace_root or $FLINT_TRELLIS_DIR, $FLINT_MIA_DIR, $FLINT_ULTRATEX_ROOT. dry_run uses placeholder model stages.","inputSchema":{"type":"object","required":["prompt"],"properties":{"prompt":{"type":"string"},"name":{"type":"string"},"out_dir":{"type":"string"},"clip":{"type":"string"},"clip_name":{"type":"string"},"in_place":{"type":"boolean"},"rig":{"type":"boolean"},"ultratex":{"type":"boolean"},"ultratex_steps":{"type":"integer"},"view_size":{"type":"integer"},"seed":{"type":"integer"},"steps":{"type":"integer"},"faces":{"type":"integer"},"texture_size":{"type":"integer"},"height_m":{"type":"number"},"preview_frames":{"type":"integer"},"preview_size":{"type":"integer"},"preview_yaw":{"type":"number"},"fast_attention":{"type":"boolean"},"use_gpu":{"type":"boolean"},"trellis_dir":{"type":"string"},"mia_dir":{"type":"string"},"ultratex_root":{"type":"string"},"show":{"type":"boolean"},"dry_run":{"type":"boolean"},"async":{"type":"boolean"}}}}')
        + ',{"name":"gen.job_status","description":"State of a gen.character job: state (running, done, error, cancelled), stage (running now), progress (finished stages / planned), stage_seconds (time in the running stage), and stages[] with stage, state, glb, preview, seconds and note. Finished stage GLBs are written (undoable) and shown when this is polled or the Studio frame runs.","inputSchema":{"type":"object","required":["job_id"],"properties":{"job_id":{"type":"integer"}}}}'
        + ',{"name":"gen.cancel","description":"Cancels a gen.character job after its current stage (finished stages stay written).","inputSchema":{"type":"object","required":["job_id"],"properties":{"job_id":{"type":"integer"}}}}'
    )


def _err(msg: String) -> Tuple[Bool, String]:
    return (True, '{"ok":false,"error":' + json_quote(msg) + "}")


struct GenStageRecord(Copyable, Movable):
    var stage: Int
    var glb_path: String
    var preview_path: String
    var seconds: Float64
    var note: String
    var glb: List[UInt8]
    var is_final: Bool

    def __init__(out self):
        self.stage = -1
        self.glb_path = String()
        self.preview_path = String()
        self.seconds = 0
        self.note = String()
        self.glb = List[UInt8]()
        self.is_final = False


struct GenJobWork(Copyable, Movable):
    """One `gen.character` job. Lives alone in a `List` (its address must not move while the
    worker runs); `records` has one slot per planned stage, filled in order and published by
    bumping the `_W_PUBLISHED` word."""
    var req: GenCharacterRequest
    var plan: List[Int]
    var records: List[GenStageRecord]
    var words: List[Int64]
    var is_error: Bool
    var cancelled: Bool
    var error: String
    var final_glb: String
    var preview: String
    var seconds: Float64

    def __init__(out self, req: GenCharacterRequest):
        self.req = req.copy()
        self.plan = gen_character_plan(req)
        self.records = List[GenStageRecord](length=len(self.plan), fill=GenStageRecord())
        self.words = List[Int64](length=_W_WORDS, fill=0)
        self.words[_W_RUNNING] = -1
        self.is_error = False
        self.cancelled = False
        self.error = String()
        self.final_glb = String()
        self.preview = String()
        self.seconds = 0

    def word(self, index: Int) -> Pointer[Atomic[Int64], origin=MutAnyOrigin]:
        return Pointer[Atomic[Int64], origin=MutAnyOrigin](unsafe_from_address=Int(self.words.unsafe_ptr()) + index * 8)

    def get(self, index: Int) -> Int:
        return Int(self.word(index)[unsafe_offset=0].load())

    def put(self, index: Int, value: Int):
        self.word(index)[unsafe_offset=0].store(Int64(value))


def _run_job(mut w: GenJobWork):
    """Worker body: every stage of the plan, each record published as soon as it is filled."""
    var t0 = Int(perf_counter_ns())
    try:
        var run = GenCharacterRun(w.req)
        while not run.done():
            if w.get(_W_CANCEL) != 0:
                w.cancelled = True
                break
            w.put(_W_STAGE_T0, Int(perf_counter_ns()))
            w.put(_W_RUNNING, run.cursor)
            var k = run.cursor
            var stage = run.run_next()
            ref rec = w.records[k]
            rec.stage = stage
            rec.glb_path = run.result.stage_glb[stage]
            rec.preview_path = run.result.stage_preview[stage]
            rec.seconds = run.result.stage_seconds[stage]
            rec.note = run.result.stage_note[stage]
            rec.glb = run.last_glb^
            run.last_glb = List[UInt8]()
            rec.is_final = run.done()
            if rec.is_final:
                w.final_glb = run.result.final_glb
                w.preview = run.result.preview
                if w.preview.byte_length() > 0 and rec.preview_path.byte_length() > 0:
                    var sheet = read_bytes(rec.preview_path)
                    _ = write_bytes(w.preview, sheet)
            w.put(_W_PUBLISHED, k + 1)
    except e:
        w.is_error = True
        w.error = String(e)
    w.put(_W_RUNNING, -1)
    w.seconds = Float64(Int(perf_counter_ns()) - t0) / 1e9


def _gen_thread(argument: Int) abi("C") -> Int:
    ref w = Pointer[GenJobWork, origin=MutAnyOrigin](unsafe_from_address=argument)[unsafe_offset=0]
    _run_job(w)
    w.put(_W_DONE, 1)
    return 0


def _commit_glb(mut studio: FlintStudioState, path: String, data: List[UInt8], label: String) -> Bool:
    var existed = file_size(path) >= 0
    var before = read_bytes(path) if existed else List[UInt8]()
    return studio.record_file_edit(path, before^, data.copy(), existed, label)


struct GenToolState(Movable):
    """Async `gen.character` jobs."""
    var jobs: List[List[GenJobWork]]
    var job_ids: List[Int]
    var job_threads: List[UInt64]
    var joined: List[Bool]
    var committed: List[Int]     # records already written + shown
    var show: List[Bool]
    var next_job_id: Int

    def __init__(out self):
        self.jobs = List[List[GenJobWork]]()
        self.job_ids = List[Int]()
        self.job_threads = List[UInt64]()
        self.joined = List[Bool]()
        self.committed = List[Int]()
        self.show = List[Bool]()
        self.next_job_id = 1

    def running_jobs(self) -> Int:
        var n = 0
        for j in self.joined:
            if not j:
                n += 1
        return n

    def start_job(mut self, var w: GenJobWork, show: Bool) -> Int:
        """Starts `w` on a 64 MiB-stack pthread (Linux) or inline fallback (non-Linux); -1 on failure."""
        var holder = List[GenJobWork]()
        holder.append(w^)
        var handle = UInt64(0)
        var arg = Int(holder.unsafe_ptr())
        var rc = Int32(0)
        comptime if CompilationTarget.is_linux():
            var attribute_words = List[UInt64](length=8, fill=0)  # pthread_attr_t: 56 bytes
            var attributes = Int(attribute_words.unsafe_ptr())
            _ = external_call["pthread_attr_init", Int32](attributes)
            _ = external_call["pthread_attr_setstacksize", Int32](attributes, UInt64(64 * 1024 * 1024))
            rc = external_call["pthread_create", Int32](Pointer(to=handle), attributes, _gen_thread, arg)
            _ = external_call["pthread_attr_destroy", Int32](attributes)
            _ = len(attribute_words)
        else:
            _ = _gen_thread(arg)
        if rc != 0:
            return -1
        var id = self.next_job_id
        self.next_job_id += 1
        self.jobs.append(holder^)
        self.job_ids.append(id)
        self.job_threads.append(handle)
        self.joined.append(False)
        self.committed.append(0)
        self.show.append(show)
        return id

    def find_job(self, id: Int) -> Int:
        for i in range(len(self.job_ids)):
            if self.job_ids[i] == id:
                return i
        return -1

    def poll(mut self, mut studio: FlintStudioState):
        """UI thread: writes (undoable) and shows every newly finished stage, joins finished
        workers. Cheap when nothing changed; call it every frame."""
        for i in range(len(self.jobs)):
            if self.joined[i]:
                continue
            var published = self.jobs[i][0].get(_W_PUBLISHED)
            while self.committed[i] < published:
                var k = self.committed[i]
                self._commit(i, k, studio)
                self.committed[i] = k + 1
            if self.jobs[i][0].get(_W_DONE) != 0 and self.committed[i] >= self.jobs[i][0].get(_W_PUBLISHED):
                comptime if CompilationTarget.is_linux():
                    if self.job_threads[i] != UInt64(0):
                        _ = external_call["pthread_join", Int32](self.job_threads[i], Int(0))
                self.joined[i] = True

    def _commit(mut self, i: Int, k: Int, mut studio: FlintStudioState):
        ref w = self.jobs[i][0]
        ref rec = w.records[k]
        var label = "gen.character " + gen_stage_name(rec.stage)
        if not _commit_glb(studio, rec.glb_path, rec.glb, label):
            w.is_error = True
            w.error = "cannot write " + rec.glb_path
            return
        if rec.is_final and w.final_glb.byte_length() > 0 and w.final_glb != rec.glb_path:
            if not _commit_glb(studio, w.final_glb, rec.glb, "gen.character final"):
                w.is_error = True
                w.error = "cannot write " + w.final_glb
                return
        rec.glb = List[UInt8]()
        if self.show[i]:
            studio.show_model(rec.glb_path)
            if rec.stage == GEN_STAGE_RIG or rec.stage == GEN_STAGE_CLIP:
                _ = rig_panel_open(studio, rec.glb_path)

    def job_json(self, i: Int, revision: Int) -> String:
        ref w = self.jobs[i][0]
        var published = min(self.committed[i], w.get(_W_PUBLISHED))
        var done = self.joined[i]
        var running = w.get(_W_RUNNING)
        var state = String("running")
        if done:
            state = "error" if w.is_error else ("cancelled" if w.cancelled else "done")
        var total = len(w.plan)
        var s = '{"ok":' + ("false" if (done and w.is_error) else "true") + ',"job_id":' + String(self.job_ids[i])
        s += ',"state":' + json_quote(state)
        if not done and running >= 0 and running < total:
            s += ',"stage":' + json_quote(gen_stage_name(w.plan[running])) + ',"stage_index":' + String(running)
            s += ',"stage_seconds":' + String(Float64(Int(perf_counter_ns()) - w.get(_W_STAGE_T0)) / 1e9)
        s += ',"stages_done":' + String(published) + ',"stages_total":' + String(total)
        s += ',"progress":' + String(Float64(published) / Float64(max(1, total)))
        s += ',"stages":['
        for k in range(total):
            if k > 0:
                s += ","
            var st = "done" if k < published else ("running" if (k == running and not done) else "pending")
            s += '{"stage":' + json_quote(gen_stage_name(w.plan[k])) + ',"state":' + json_quote(st)
            if k < published:
                ref rec = w.records[k]
                s += ',"glb":' + json_quote(rec.glb_path) + ',"preview":' + json_quote(rec.preview_path)
                s += ',"seconds":' + String(rec.seconds) + ',"note":' + json_quote(rec.note)
            else:
                s += ',"glb":' + json_quote(gen_character_stage_path(w.req, w.plan[k]))
            s += "}"
        s += "]"
        if done and not w.is_error and not w.cancelled:
            s += ',"glb":' + json_quote(w.final_glb) + ',"preview":' + json_quote(w.preview) + ',"seconds":' + String(w.seconds)
        if w.is_error:
            s += ',"error":' + json_quote(w.error)
        s += ',"revision":' + String(revision) + "}"
        return s

    def shutdown(mut self):
        """Cancels and waits for running workers (their records must outlive them)."""
        for i in range(len(self.jobs)):
            if not self.joined[i]:
                self.jobs[i][0].put(_W_CANCEL, 1)
                comptime if CompilationTarget.is_linux():
                    if self.job_threads[i] != UInt64(0):
                        _ = external_call["pthread_join", Int32](self.job_threads[i], Int(0))
                self.joined[i] = True


# ============================================================================
# Dispatch
# ============================================================================

def _dir_arg(ws: String, raw: String, env_a: String, env_b: String) raises -> String:
    if raw.byte_length() > 0:
        return _sanitize_workspace_path(ws, raw, allow_root_dir=False)
    var d = getenv(env_a)
    if d.byte_length() == 0 and env_b.byte_length() > 0:
        d = getenv(env_b)
    return d


def gen_request_from_args(ws: String, doc: JsonDocument, args: Int) raises -> GenCharacterRequest:
    """`gen.character` arguments to a request (paths sandboxed to `ws`; validated)."""
    var req = GenCharacterRequest(doc.text(doc.object_get(args, "prompt"), ""), "")
    req.out_dir = _sanitize_workspace_path(ws, doc.text(doc.object_get(args, "out_dir"), "gen"), allow_root_dir=True)
    req.name = doc.text(doc.object_get(args, "name"), "character")
    req.seed = doc.integer(doc.object_get(args, "seed"), 42)
    req.steps = doc.integer(doc.object_get(args, "steps"), 25)
    req.faces = doc.integer(doc.object_get(args, "faces"), 200000)
    req.texture_size = doc.integer(doc.object_get(args, "texture_size"), 2048)
    req.ultratex = doc.boolean(doc.object_get(args, "ultratex"), False)
    req.ultratex_steps = doc.integer(doc.object_get(args, "ultratex_steps"), 25)
    req.view_size = doc.integer(doc.object_get(args, "view_size"), 1024)
    req.rig = doc.boolean(doc.object_get(args, "rig"), True)
    var clip = doc.text(doc.object_get(args, "clip"), "")
    if clip.byte_length() > 0:
        req.clip_bvh = sanitize_output_path(ws, clip)
    req.clip_name = doc.text(doc.object_get(args, "clip_name"), "walk")
    req.in_place = doc.boolean(doc.object_get(args, "in_place"), False)
    req.height_m = Float32(doc.number(doc.object_get(args, "height_m"), 1.75))
    req.preview_frames = doc.integer(doc.object_get(args, "preview_frames"), 8)
    req.preview_size = doc.integer(doc.object_get(args, "preview_size"), 256)
    req.preview_yaw = Float32(doc.number(doc.object_get(args, "preview_yaw"), 30))
    req.fast_attention = doc.boolean(doc.object_get(args, "fast_attention"), False)
    req.use_gpu = doc.boolean(doc.object_get(args, "use_gpu"), True)
    req.dry_run = doc.boolean(doc.object_get(args, "dry_run"), False)
    if not req.dry_run:
        req.trellis_dir = _dir_arg(ws, doc.text(doc.object_get(args, "trellis_dir"), ""), "FLINT_TRELLIS_DIR", "TRELLIS_DIR")
        if req.rig:
            req.mia_dir = _dir_arg(ws, doc.text(doc.object_get(args, "mia_dir"), ""), "FLINT_MIA_DIR", "MIA_DIR")
        if req.ultratex:
            req.ultratex_root = _dir_arg(ws, doc.text(doc.object_get(args, "ultratex_root"), ""), "FLINT_ULTRATEX_ROOT", "")
    gen_character_validate(req)
    return req^


def dispatch_gen_tool(
    mut st: GenToolState,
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
    mut st: GenToolState,
    ws: String,
    tool_name: String,
    doc: JsonDocument,
    args: Int,
    mut studio: FlintStudioState,
) raises -> Tuple[Bool, String]:
    if tool_name == "gen.job_status" or tool_name == "gen.cancel":
        var id = doc.integer(doc.object_get(args, "job_id"), -1)
        var i = st.find_job(id)
        if i < 0:
            return _err("no job " + String(id))
        if tool_name == "gen.cancel" and not st.joined[i]:
            st.jobs[i][0].put(_W_CANCEL, 1)
        return (False, st.job_json(i, studio.rig_revision))

    if tool_name == "gen.character":
        var req = gen_request_from_args(ws, doc, args)
        var show = doc.boolean(doc.object_get(args, "show"), True)
        if doc.boolean(doc.object_get(args, "async"), True):
            if st.running_jobs() >= GEN_MAX_JOBS:
                return _err("too many gen jobs in flight; poll gen.job_status first")
            var plan = gen_character_plan(req)
            var id = st.start_job(GenJobWork(req), show)
            if id < 0:
                return _err("cannot start a worker thread")
            var stages = String("[")
            for k in range(len(plan)):
                if k > 0:
                    stages += ","
                stages += json_quote(gen_stage_name(plan[k]))
            return (
                False,
                '{"ok":true,"pending":true,"job_id":' + String(id) + ',"stages":' + stages + "]"
                + ',"glb":' + json_quote(gen_character_final_path(req)) + ',"revision":' + String(studio.rig_revision) + "}",
            )
        # synchronous: same worker body on this thread, then commit everything
        var w = GenJobWork(req)
        _run_job(w)
        w.put(_W_DONE, 1)
        var holder = List[GenJobWork]()
        holder.append(w^)
        st.jobs.append(holder^)
        st.job_ids.append(st.next_job_id)
        st.next_job_id += 1
        st.job_threads.append(0)
        st.joined.append(False)
        st.committed.append(0)
        st.show.append(show)
        var i = len(st.jobs) - 1
        var published = st.jobs[i][0].get(_W_PUBLISHED)
        while st.committed[i] < published:
            var k = st.committed[i]
            st._commit(i, k, studio)
            st.committed[i] = k + 1
        st.joined[i] = True
        return (st.jobs[i][0].is_error, st.job_json(i, studio.rig_revision))

    return _err("unknown gen tool " + tool_name)
