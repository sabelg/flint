"""Flint Studio MCP v2 Server & Domain Tool Dispatch Handlers (`studio_mcp_handlers.mojo`).

Studio-side MCP v2 implementation layered *above* `flint.devtools.mcp_transport`:
  - `McpServerV2` implementing `McpTransportHandler` for zero-copy dispatch from `FlintMcpUnixListener`.
  - Clean 4-domain tool dispatch split across all 38 tools:
    1. `_dispatch_ecs_scene_tool` (ECS query/spawn/patch/despawn, transform, save/load, batch_apply)
    2. `_dispatch_art_procedural_tool` (viewport capture, GPU inspect, NPR cel, post-FX, atmosphere,
       mood, materials, lights, camera, procedural meshes & forge assets)
    3. `_dispatch_assets_cook_tool` (asset import/list/cook, prefab spawn, project package)
    4. `_dispatch_code_pie_runtime_tool` (physics step/raycast/triggers, nav bake/query, anim, audio,
       PIE control, undo/redo, async gameplay build & diagnostics)
  - Software viewport preview fallback (`_render_studio_software_preview`) and Studio enum mappers.
"""
from std.collections import (
    Dict,
    Optional,
)
from std.ffi import external_call
from std.math import (
    isfinite,
    max,
    min,
    sin,
)
from flint.anim.mocap_types import (
    MbQuat,
    MbVec3,
    MbXform,
)
from flint.anim.neural_motion import (
    NEURAL_CONTEXT_FRAMES,
    NEURAL_SAMPLE_RATE,
    NeuralInbetweenComponent,
)
from flint.assets.asset_ref import AssetRef
from flint.assets.cooker_v2 import (
    DEFAULT_COOK_CACHE_DIR,
    cook_workspace,
)
from flint.assets.flpk_v3 import ASSET_KIND_RAW
from flint.assets.geometry_kit import (
    KitOptions,
    process_model,
)
from flint.assets.glb_native import (
    load_native_glb,
    parse_native_glb,
)
from flint.assets.glb_writer import (
    encode_native_glb,
    write_native_glb,
)
from flint.devtools.mcp_anim import (
    AnimToolState,
    dispatch_anim_tool,
    is_anim_tool,
)
from flint.devtools.mcp_gen import (
    GenToolState,
    dispatch_gen_tool,
    is_gen_tool,
)
from flint.ml.siglip.model import SiglipModel
from flint.ml.siglip.search import (
    AssetIndex,
    ASSET_GLB,
)
from flint.assets.image import decode_png
from flint.studio.creative_jobs import (
    _receipt,
    _reserve,
    _live_args,
    run_creative_worker,
)
from flint.studio.creative_panel import (
    CreativeWorkflow,
    creative_workflows,
)
from flint.studio.creative_render import save_creative_text
from flint.studio.model_inspector import model_inspector_json
from flint.assets.json import (
    JsonDocument,
    parse_json,
)
from flint.assets.json_write import (
    json_quote,
    json_text,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.assets.server import AssetServer
from flint.core.build_info import build_stamp
from flint.core.jobs import JobPool
from flint.core.math import (
    Quat,
    Vec3,
)
from flint.devtools.job_runner import (
    JOB_KIND_COOK,
    JOB_KIND_TASK,
    JOB_SUCCEEDED,
    JobRunner,
)
from flint.devtools.mcp_auth import (
    McpSessionAuth,
    verify_mcp_envelope,
)
from flint.devtools.mcp_transport import (
    JSONRPC_INVALID_PARAMS,
    JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND,
    JSONRPC_PARSE_ERROR,
    MAX_MCP_INLINE_IMAGE_BYTES,
    MAX_MCP_MESSAGE_BYTES,
    MAX_MCP_TOOL_EVENTS,
    MCP_APPROVED_REPLAY_TTL_SEC,
    MCP_ASYNC_BUILD_TIMEOUT_SEC,
    MCP_COOK_WORKER_FLAG,
    MCP_ERR_NOT_INITIALIZED,
    MCP_ERR_UNAUTHORIZED,
    MCP_GATE_ALL,
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    MCP_MAX_FINISHED_BUILDS,
    MCP_MAX_IMPORT_BYTES,
    MCP_MAX_PENDING_BUILDS,
    MCP_ONCE_GRANT_TTL_SEC,
    MCP_PENDING_COOK,
    MCP_PENDING_GAMEPLAY_BUILD,
    MCP_PENDING_PACKAGE,
    MCP_PROTOCOL_VERSION,
    McpClientSession,
    McpToolEvent,
    McpTransportHandler,
    _EINTR,
    _S_IFDIR,
    _S_IFMT,
    _abs_path_has_hidden_segment,
    _canonical_args_json,
    _capture_writes_outside_scratch,
    _compact_rx,
    _const_time_str_eq,
    _cook_report_json,
    _extract_affected_entities,
    _extract_cook_report_fields,
    _first_str_arg,
    _fmt_json_f64,
    _fmt_vec3_json,
    _has_forbidden_path_bytes,
    _is_forbidden_abs_src,
    _is_supported_asset_ext,
    _json_raw_id,
    _jsonrpc_err,
    _jsonrpc_ok,
    _lstat_mode_uid,
    _mcp_prompts_list_json,
    _mcp_resources_list_json,
    _mcp_tool_result,
    _mcp_tool_result_with_images,
    _mcp_tools_list_json,
    _normalize_abs_lexical,
    _parse_finite_f32_arg,
    _parse_quat_arg,
    _parse_strict_json_int,
    _parse_vec3_arg,
    _realpath_existing,
    _resolve_packaged_flpk_name,
    _resolve_workspace_root,
    _sanitize_workspace_path,
    _sanitize_workspace_rel_and_abs,
    _split_and_reject_dotdot,
    _strip_trailing_slashes,
    base64_encode_list,
    encode_mcp_frame,
    mcp_consume_once_grant,
    mcp_extract_auth_token,
    mcp_grant_token,
    mcp_tool_allowed_in_batch,
    mcp_tool_is_mutating,
    mcp_version_has_structured_content,
    negotiate_mcp_protocol_version,
    parse_mcp_frame_at,
    sanitize_output_path,
    send_span_bounded,
)
from flint.devtools.problems import (
    DIAG_ERROR,
    DIAG_SRC_BUILD,
    DIAG_WARNING,
    Diagnostic,
    ProblemStore,
    severity_label,
)
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_NOT_REGULAR,
    SAFE_FS_OK,
    SAFE_FS_TOO_LARGE,
    ConfinedPath,
    read_agent_file,
    resolve_confined_path,
    write_confined_durable_bytes,
)
from flint.devtools.tweaks import TweakPanel
from flint.ecs.world import Entity
from flint.ml.diff_material import (
    MaterialFitConfig,
    fit_material_from_rgb,
)
from flint.ml.neural_motion_bridge import (
    MotionBricksBridgeResource,
    MotionBricksWorker,
    make_default_soma_skeleton,
)
from flint.nav.plugin import NavPluginStateResource
from flint.platform.os import (
    env_now,
    env_value,
    file_size,
    get_time,
    is_directory,
    is_symlink,
    last_errno,
    list_directory,
    make_dirs,
    parent_directory,
    read_bytes,
    real_path,
    write_file_durable,
)
from flint.procedural.biome_scatter import (
    BiomeExclusionZone,
    BiomeLayerRule,
    BiomeScatterGraph,
)
from flint.procedural.layout_solver import solve_layout
from flint.procedural.model_assembly import (
    ModelAssembly,
    ModelPartCache,
    evaluate_assembly_cached,
    evaluate_model_source,
    is_model_assembly,
)
from flint.procedural.model_edit import read_model_declaration
from flint.procedural.model_recipe import parse_model_recipe
from flint.studio.video_render import render_programmatic_video
from flint.studio.render_reel import render_product_reel
from flint.studio.model_source import StudioModelSource
from flint.studio.revision_artifacts import (
    publish_revision_artifact,
    revision_digest,
)
from flint.render.model_review import (
    render_model_contact_sheet,
    render_model_material_preview,
)
from flint.procedural.sdf import (
    SdfDcConfig,
    SdfGraph,
    contour_sdf,
)
from flint.procedural.weathering import (
    WeatheringConfig,
    bake_weathering_masks,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.material_graph import MaterialAsset
from flint.render.plugin import (
    PointLightComponent,
    SpotLightComponent,
)
from flint.render.render_world import ScalableRenderer
from flint.render.simd_canvas import pack_argb
from flint.scene.scene import (
    Prefab,
    PrefabInstanceComponent,
    load_flprefab_bytes,
)
from flint.scene.transform_hierarchy import (
    GlobalTransform,
    LocalTransform,
    PrevGlobalTransform,
)
from flint.studio.agent_director import DirectorGraph
from flint.studio.agent_memory import AgentMemoryStore
from flint.studio.studio_app import (
    PIE_STOPPED,
    TX_BATCH_EDIT,
    TX_SPAWN_ENTITY,
    EditorTransaction,
    FlintStudioState,
    StudioArtEnvState,
    StudioEntityMetaComponent,
    StudioStyleComponent,
    _copy_proc_mat_dict,
    _resolve_flint_launcher_path,
)
from flint.studio.mcp_art import (
    _clamp_color_u8,
    _render_studio_software_preview,
    _scene_world_bounds,
    dispatch_mcp_art_tool,
)
from flint.studio.mcp_assets import dispatch_mcp_assets_tool
from flint.studio.mcp_ecs import (
    _resolve_entity_ref,
    dispatch_mcp_ecs_tool,
)
from flint.studio.mcp_runtime import (
    _append_tweaks_from_panel,
    dispatch_mcp_runtime_tool,
    mcp_tool_studio_publish_web,
)
from flint.studio.mcp_studio2 import (
    _ensure_memory_store,
    _studio2_augment_resources_list_json,
    _studio2_augment_tools_list_json,
    _studio2_tool_is_mutating,
    dispatch_mcp_studio2_tool,
)

def canonical_siglip_cache_path(workspace_root: String, model_name: String) -> String:
    """Returns the canonical workspace SigLIP AssetIndex cache path `.flint/gen/.siglip_<model>.flsg` (`#090`)."""
    var base = workspace_root if workspace_root.byte_length() > 0 else String(".")
    var gen_dir = base + "/.flint/gen"
    _ = make_dirs(gen_dir)
    return gen_dir + "/.siglip_" + model_name + ".flsg"


def _extract_markdown_section(md: String, section_query: String) -> String:
    """Returns a section-indexed table of contents + requested section (or full doc when `section_query` is empty)."""
    var q = String(section_query.strip()).lower()
    var lines = md.split("\n")
    var toc = String("# Flint Art Recipes — Section Index\n")
    var section_body = String("")
    var in_match = False
    for i in range(len(lines)):
        var ln = String(lines[i])
        if ln.startswith("## "):
            var heading = String(ln[byte=3:ln.byte_length()])
            toc += "- " + heading + "\n"
            if q.byte_length() > 0:
                in_match = heading.lower().find(q) >= 0
        if in_match:
            section_body += ln + "\n"
    if q.byte_length() > 0 and section_body.byte_length() > 0:
        return toc + "\n" + section_body
    if md.byte_length() > 24000:
        return toc + "\n" + String(md[byte=0:24000]) + "\n... (use flint://docs/art_recipes#<section> to read a specific section)\n"
    return toc + "\n" + md



struct McpServerV2(Movable, McpTransportHandler):
    var initialized: Bool
    var requests_handled: Int
    var tool_calls_handled: Int
    var client_name: String
    var workspace_root: String
    var auth_token: String
    var session_authenticated: Bool
    var session_auth: McpSessionAuth
    var hmac_auth_enabled: Bool
    var director_session_id: String
    var director_stage_id: Int
    var director_role: UInt8
    var hmac_verified_count: UInt64
    var hmac_rejected_count: UInt64
    var last_auth_error: String
    var last_verified_seq: UInt64
    var _active_signed_envelope: String
    var trigger_event_cursor: Int
    var diagnostics_store: ProblemStore
    var tool_events: List[McpToolEvent]
    var next_event_seq: UInt64
    var gate_mode: Int
    var once_allow_tools: List[String]
    var session_allow_tools: List[String]
    var model_part_cache: ModelPartCache
    var proc_mesh_cache_keys: List[String]
    var proc_mesh_cache_mesh_ids: List[Int]
    var proc_mesh_cache_mat_ids: List[Int]
    var build_jobs: JobRunner
    """Async `code.build_hot_reload` jobs; finished by `code.build_status` on the UI thread."""
    var pending_build_ids: List[Int]
    var pending_build_rel_so: List[String]
    var pending_build_abs_so: List[String]
    var pending_build_deadline: List[Float64]
    var pending_build_owner: List[Int]
    var pending_build_kind: List[Int]
    """`MCP_PENDING_*` of each pending job (gameplay build, package, cook)."""
    var pending_build_extra: List[String]
    """Kind-specific JSON fields echoed in the finished result (profile, loose_assets, ...)."""
    var finished_build_results: Dict[Int, String]
    var finished_build_failed: Dict[Int, Bool]
    var finished_build_owner: Dict[Int, Int]
    var finished_build_order: List[Int]
    """Oldest-first ids of remembered results; only the last `MCP_MAX_FINISHED_BUILDS` are kept."""
    var client_peer_pids: Dict[Int, Int]
    """`SO_PEERCRED` pid of each socket connection (used to recognise Studio's own ACP agent)."""
    var dropped_client_keys: List[Int]
    """Connections closed since the host last called `take_dropped_clients`."""
    var approved_replay_keys: List[String]
    var approved_replay_results: List[String]
    var approved_replay_at: List[Float64]
    """Results of calls Studio re-ran after the user approved them, so the agent's identical retry
    gets the result instead of running the call a second time."""
    var _gate_bypass: Bool
    var _replay_step_id: UInt64
    var _last_outcome_json: String
    var _last_outcome_failed: Bool
    var client_sessions: List[McpClientSession]
    """Stored state of every client except the active one, whose state lives in the fields above."""
    var active_client_key: Int
    var _has_new_peer_pid: Bool
    var default_gate_mode: Int
    """Gate a newly connected socket client starts with. `MCP_GATE_MUTATING` unless the host chose
    otherwise with `set_gate_mode`: an agent Studio has not mapped never runs mutating tools unasked."""
    var turn_allow: Bool
    var protocol_version: String
    var require_initialize: Bool
    """Reject everything but `initialize`/`ping` until `initialize`. Always on for socket clients;
    `serve_stdio_loop` turns it on for its client. The in-process key-0 API stays lenient."""
    var cook_helper_exe: String
    """Executable that understands `MCP_COOK_WORKER_FLAG` (Studio sets its own `/proc/self/exe`). With it,
    socket-client cooks (including `force_recook`) always run in a child process, so the editor's frame
    loop never blocks even when `<engine>/build/flint-pack` was never built. Empty: only flint-pack."""
    var import_allow_dirs: List[String]
    """Directories outside the workspace that `asset.import` may read from (`allow_import_dir`,
    `FLINT_MCP_IMPORT_DIRS`). Everything else outside the workspace is refused."""
    var suppress_stdio_on_gpu_init: Bool
    """True in `--mcp-stdio` so lazy headless Vulkan initialization silences fd 1/2."""
    var _last_inline_images_b64: List[String]
    var _last_inline_images_mime: List[String]
    """Transient inline MCP `image` content blocks populated by visual/playtest tools during a single call."""
    var siglip: Optional[SiglipModel]
    var siglip_dir: String
    var anim: AnimToolState
    var gen: GenToolState

    def __init__(out self, workspace_root: String = ".", auth_token: String = ""):
        self.initialized = False
        self.requests_handled = 0
        self.tool_calls_handled = 0
        self.client_name = String("unknown-mcp-client")
        self.workspace_root = workspace_root if workspace_root.byte_length() > 0 else String(".")
        self.auth_token = auth_token
        self.session_authenticated = auth_token.byte_length() == 0
        self.session_auth = McpSessionAuth(UInt64(1))
        self.hmac_auth_enabled = False
        self.director_session_id = String("")
        self.director_stage_id = -1
        self.director_role = 0
        self.hmac_verified_count = 0
        self.hmac_rejected_count = 0
        self.last_auth_error = String("")
        self.last_verified_seq = 0
        self._active_signed_envelope = String("")
        self.trigger_event_cursor = 0
        self.diagnostics_store = ProblemStore()
        self.tool_events = List[McpToolEvent]()
        self.next_event_seq = 1
        self.gate_mode = MCP_GATE_AUTO
        self.once_allow_tools = List[String]()
        self.session_allow_tools = List[String]()
        self.model_part_cache = ModelPartCache()
        self.proc_mesh_cache_keys = List[String]()
        self.proc_mesh_cache_mesh_ids = List[Int]()
        self.proc_mesh_cache_mat_ids = List[Int]()
        self.build_jobs = JobRunner()
        self.pending_build_ids = List[Int]()
        self.pending_build_rel_so = List[String]()
        self.pending_build_abs_so = List[String]()
        self.pending_build_deadline = List[Float64]()
        self.pending_build_owner = List[Int]()
        self.pending_build_kind = List[Int]()
        self.pending_build_extra = List[String]()
        self.finished_build_results = Dict[Int, String]()
        self.finished_build_failed = Dict[Int, Bool]()
        self.finished_build_owner = Dict[Int, Int]()
        self.finished_build_order = List[Int]()
        self.client_peer_pids = Dict[Int, Int]()
        self.dropped_client_keys = List[Int]()
        self.approved_replay_keys = List[String]()
        self.approved_replay_results = List[String]()
        self.approved_replay_at = List[Float64]()
        self._gate_bypass = False
        self._replay_step_id = 0
        self._last_outcome_json = String()
        self._last_outcome_failed = False
        self.client_sessions = List[McpClientSession]()
        self.active_client_key = 0
        self.default_gate_mode = MCP_GATE_MUTATING
        self.turn_allow = False
        self.protocol_version = String(MCP_PROTOCOL_VERSION)
        self.require_initialize = False
        self.cook_helper_exe = String()
        self.import_allow_dirs = List[String]()
        self.suppress_stdio_on_gpu_init = False
        self._last_inline_images_b64 = List[String]()
        self._last_inline_images_mime = List[String]()
        self.siglip = None
        self.siglip_dir = String()
        self.anim = AnimToolState()
        self.gen = GenToolState()
        self._has_new_peer_pid = False
        var env_dirs = env_value("FLINT_MCP_IMPORT_DIRS")
        if env_dirs.byte_length() > 0:
            for part in env_dirs.split(":"):
                self.allow_import_dir(String(part))

    def poll_jobs(mut self, mut studio: FlintStudioState):
        """UI thread, every frame: commits finished async `anim.*` / `gen.*` work (undoable file
        writes, viewport refresh) and auto-syncs `SO_PEERCRED` director auth & dirty asset index."""
        if (
            studio.agent_runtime.has_pending_mcp_auth_binding
            or self._has_new_peer_pid
            or (studio.creative_asset_index_dirty and self.siglip)
        ):
            _ = self.sync_director_auth_sessions(studio)
            self._has_new_peer_pid = False
        self.anim.poll(studio)
        self.gen.poll(studio)

    def shutdown_jobs(mut self):
        """Cancels `gen.*` jobs after their current stage and waits for every worker thread."""
        self.gen.shutdown()
        self.anim.shutdown()

    def _attach_inline_png(mut self, png_bytes: List[UInt8]) -> Bool:
        """Encodes `png_bytes` as base64 and attaches an inline MCP `image/png` block if within cap."""
        if len(png_bytes) == 0 or len(png_bytes) > MAX_MCP_INLINE_IMAGE_BYTES:
            return False
        var total_b64 = 0
        for i in range(len(self._last_inline_images_b64)):
            total_b64 += self._last_inline_images_b64[i].byte_length()
        var est_b64 = ((len(png_bytes) + 2) // 3) * 4
        if total_b64 + est_b64 > (MAX_MCP_MESSAGE_BYTES - 262144):
            return False
        var b64 = base64_encode_list(png_bytes)
        if b64.byte_length() == 0:
            return False
        self._last_inline_images_b64.append(b64^)
        self._last_inline_images_mime.append(String("image/png"))
        return True

    def allow_import_dir(mut self, dir_path: String):
        """Lets `asset.import` read source files below `dir_path` (absolute; symlinks never followed)."""
        var d = String(dir_path.strip())
        if d.byte_length() == 0 or not d.startswith("/"):
            return
        while d.byte_length() > 1 and d.endswith("/"):
            var d_trim = String(d[byte = 0 : d.byte_length() - 1])
            d = d_trim^
        if d not in self.import_allow_dirs:
            self.import_allow_dirs.append(d)

    def set_client_turn_allowance(mut self, key: Int, on: Bool):
        """Host-driven "approve for turn": while set, `key`'s gated calls pass without a prompt."""
        if key == self.active_client_key:
            self.turn_allow = on
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].turn_allow = on

    # ---- Per-client sessions ----
    @staticmethod
    def _sanitize_gate(mode: Int) -> Int:
        if mode == MCP_GATE_MUTATING or mode == MCP_GATE_ALL:
            return mode
        return MCP_GATE_AUTO

    def _find_stored(self, key: Int) -> Int:
        for i in range(len(self.client_sessions)):
            if self.client_sessions[i].client_key == key:
                return i
        return -1

    def select_client(mut self, key: Int):
        """Makes `key` the active client: its name, init flag, gate mode, per-client HMAC auth,
        bound Director session identity, and approvals are swapped into the server fields, so
        approvals or auth state for one agent never leak into another client."""
        if key == self.active_client_key:
            return
        var cur = McpClientSession(self.active_client_key, self.gate_mode)
        cur.client_name = self.client_name
        cur.initialized = self.initialized
        cur.trigger_event_cursor = self.trigger_event_cursor
        cur.turn_allow = self.turn_allow
        cur.protocol_version = self.protocol_version
        cur.session_auth = self.session_auth.copy()
        cur.hmac_auth_enabled = self.hmac_auth_enabled
        cur.session_authenticated = self.session_authenticated
        cur.director_session_id = self.director_session_id
        cur.director_stage_id = self.director_stage_id
        cur.director_role = self.director_role
        swap(cur.once_allow_tools, self.once_allow_tools)
        swap(cur.session_allow_tools, self.session_allow_tools)
        var si = self._find_stored(key)
        var nxt = self.client_sessions.pop(si) if si >= 0 else McpClientSession(key, self.default_gate_mode)
        if si < 0:
            nxt.session_authenticated = self.auth_token.byte_length() == 0
        self.client_sessions.append(cur^)
        self.active_client_key = key
        self.client_name = nxt.client_name
        self.initialized = nxt.initialized
        self.gate_mode = nxt.gate_mode
        self.trigger_event_cursor = nxt.trigger_event_cursor
        self.turn_allow = nxt.turn_allow
        self.protocol_version = nxt.protocol_version
        self.session_auth = nxt.session_auth.copy()
        self.hmac_auth_enabled = nxt.hmac_auth_enabled
        self.session_authenticated = nxt.session_authenticated
        self.director_session_id = nxt.director_session_id
        self.director_stage_id = nxt.director_stage_id
        self.director_role = nxt.director_role
        self._active_signed_envelope = String("")
        swap(self.once_allow_tools, nxt.once_allow_tools)
        swap(self.session_allow_tools, nxt.session_allow_tools)

    def forget_client(mut self, key: Int):
        """Drops a disconnected client's session; a later connection never inherits its approvals."""
        if key == 0:
            return
        if key == self.active_client_key:
            self.select_client(0)
        var si = self._find_stored(key)
        if si >= 0:
            _ = self.client_sessions.pop(si)
        try:
            if key in self.client_peer_pids:
                _ = self.client_peer_pids.pop(key)
        except:
            pass
        # Its approved-call results and in-flight builds die with it.
        var prefix = String(key) + "\x1f"
        var ri = len(self.approved_replay_keys) - 1
        while ri >= 0:
            if self.approved_replay_keys[ri].startswith(prefix):
                _ = self.approved_replay_keys.pop(ri)
                _ = self.approved_replay_results.pop(ri)
                _ = self.approved_replay_at.pop(ri)
            ri -= 1
        var bi = len(self.pending_build_ids) - 1
        while bi >= 0:
            if self.pending_build_owner[bi] == key:
                _ = self.build_jobs.cancel(self.pending_build_ids[bi])
                self._pop_pending(bi)
            bi -= 1
        self.dropped_client_keys.append(key)

    def take_dropped_clients(mut self) -> List[Int]:
        """Connection keys closed since the last call, so the host can release their agent sessions."""
        var out = List[Int]()
        swap(out, self.dropped_client_keys)
        return out^

    def set_client_peer_pid(mut self, key: Int, pid: Int):
        var prev = self.client_peer_pids.get(key, -1)
        self.client_peer_pids[key] = pid
        if pid > 0 and prev != pid:
            self._has_new_peer_pid = True

    def peer_pid_of(self, key: Int) -> Int:
        return self.client_peer_pids.get(key, -1)

    def _remember_build_result(mut self, bid: Int, failed: Bool, res: String):
        self.finished_build_results[bid] = res
        self.finished_build_failed[bid] = failed
        self.finished_build_owner[bid] = self.active_client_key
        self.finished_build_order.append(bid)
        while len(self.finished_build_order) > MCP_MAX_FINISHED_BUILDS:
            var old = self.finished_build_order.pop(0)
            try:
                if old in self.finished_build_results:
                    _ = self.finished_build_results.pop(old)
                if old in self.finished_build_failed:
                    _ = self.finished_build_failed.pop(old)
                if old in self.finished_build_owner:
                    _ = self.finished_build_owner.pop(old)
            except:
                pass

    def _pop_pending(mut self, k: Int):
        _ = self.pending_build_ids.pop(k)
        _ = self.pending_build_rel_so.pop(k)
        _ = self.pending_build_abs_so.pop(k)
        _ = self.pending_build_deadline.pop(k)
        _ = self.pending_build_owner.pop(k)
        _ = self.pending_build_kind.pop(k)
        _ = self.pending_build_extra.pop(k)

    def _start_async_job(
        mut self,
        kind: Int,
        job_kind: Int,
        title: String,
        argv: List[String],
        cwd: String,
        rel_path: String,
        abs_path: String,
        extra_json: String,
    ) -> Tuple[Bool, String]:
        """Starts `argv` in the background for the active socket client; `code.build_status` finishes it."""
        if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
            return (True, '{"ok":false,"error":"too many jobs in flight; poll code.build_status first"}')
        var jid = self.build_jobs.start_argv_job(job_kind, title, argv, cwd)
        if jid < 0:
            return (True, '{"ok":false,"error":' + json_quote("failed to start " + title) + "}")
        self.pending_build_ids.append(jid)
        self.pending_build_rel_so.append(rel_path)
        self.pending_build_abs_so.append(abs_path)
        self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
        self.pending_build_owner.append(self.active_client_key)
        self.pending_build_kind.append(kind)
        self.pending_build_extra.append(extra_json)
        return (
            False,
            '{"ok":true,"pending":true,"build_id":' + String(jid) + ',"job":' + json_quote(title)
            + ',"poll":"code.build_status"}',
        )

    def _package_result_json(self, studio: FlintStudioState, abs_out: String, rel_out: String, extra: String) -> String:
        var manifest_path = abs_out + "/MANIFEST.txt"
        var run_sh_path = abs_out + "/run.sh"
        var pack_name = _resolve_packaged_flpk_name(manifest_path)
        var flpk_path = (abs_out + "/" + pack_name) if pack_name.byte_length() > 0 else String("")
        var has_flpk = flpk_path.byte_length() > 0 and file_size(flpk_path) > 0
        return (
            '{"ok":true,"output_dir":' + json_quote(rel_out)
            + ',"abs_output_dir":' + json_quote(abs_out)
            + ',"run_sh":' + json_quote(run_sh_path)
            + ',"has_assets_flpk":' + ("true" if has_flpk else "false")
            + ',"assets_flpk":' + json_quote(flpk_path if has_flpk else String(""))
            + ',"manifest":' + json_quote(manifest_path if file_size(manifest_path) > 0 else String(""))
            + extra
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}"
        )

    def tick_builds(mut self):
        """Called once per editor frame: drains build pipes (a chatty compiler can never stall on a
        full pipe while nobody polls), cancels builds past their deadline, and keeps reaping
        cancelled jobs (their process groups get SIGKILL after the grace period)."""
        if len(self.pending_build_ids) == 0:
            if self.build_jobs.reaping_count() > 0:
                _ = self.build_jobs.poll_all()
            return
        _ = self.build_jobs.poll_all()
        var now = get_time()
        for k in range(len(self.pending_build_ids)):
            if now > self.pending_build_deadline[k]:
                var bj = self.build_jobs.find_index(self.pending_build_ids[k])
                if bj >= 0 and self.build_jobs.jobs[bj].is_running():
                    _ = self.build_jobs.cancel(self.pending_build_ids[k])

    @staticmethod
    def call_fingerprint(client_key: Int, tool_name: String, args_json: String) -> String:
        """Identity of one exact call by one client: approvals are bound to it, never to the tool name."""
        return String(client_key) + "\x1f" + tool_name + "\x1f" + _canonical_args_json(args_json)

    def _take_replayed_result(mut self, fp: String) -> Tuple[Bool, String]:
        var now = get_time()
        var i = len(self.approved_replay_keys) - 1
        while i >= 0:
            if now - self.approved_replay_at[i] > MCP_APPROVED_REPLAY_TTL_SEC:
                _ = self.approved_replay_keys.pop(i)
                _ = self.approved_replay_results.pop(i)
                _ = self.approved_replay_at.pop(i)
            i -= 1
        for k in range(len(self.approved_replay_keys)):
            if self.approved_replay_keys[k] == fp:
                var res = self.approved_replay_results[k]
                _ = self.approved_replay_keys.pop(k)
                _ = self.approved_replay_results.pop(k)
                _ = self.approved_replay_at.pop(k)
                return (True, res^)
        return (False, String(""))

    def replay_approved_call(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        return self._replay_approved(client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, False, 0)

    def replay_approved_call_with_renderer(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        return self._replay_approved(
            client_key, tool_name, args_json, step_id, target_editor_id, studio, assets, pool, True, Int(Pointer(to=ren))
        )

    def _replay_approved(
        mut self,
        client_key: Int,
        tool_name: String,
        args_json: String,
        step_id: UInt64,
        target_editor_id: UInt64,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        """Runs a call the user approved in the Agents panel exactly as the agent sent it, attributed to
        that agent, and remembers the result so the agent's identical retry does not run it twice.
        `target_editor_id` re-targets the call at the entity the user saw, even if its slot moved."""
        var prev_key = self.active_client_key
        var prev_auth = self.session_authenticated
        self.select_client(client_key)
        self.session_authenticated = True
        var call_args = String(args_json.strip())
        if call_args.byte_length() < 2 or not call_args.startswith("{"):
            call_args = String("{}")
        if target_editor_id != 0:
            var ab = call_args.as_bytes()
            var body = String(unsafe_from_utf8=ab[1 : len(ab) - 1])
            var sep = "," if body.strip().byte_length() > 0 else ""
            call_args = '{"editor_id":' + String(target_editor_id) + sep + body + "}"
        var req = (
            '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
            + json_quote(tool_name) + ',"arguments":' + call_args + "}}"
        )
        var raw = List[UInt8](capacity=req.byte_length())
        for b in req.as_bytes():
            raw.append(b)
        self._gate_bypass = True
        self._replay_step_id = step_id
        self._last_outcome_json = String("")
        var resp = self._handle_request_bytes(raw, studio, assets, pool, has_renderer, ren_ptr)
        self._gate_bypass = False
        self._replay_step_id = 0
        if self._last_outcome_json.byte_length() > 0:
            self.approved_replay_keys.append(Self.call_fingerprint(client_key, tool_name, args_json))
            self.approved_replay_results.append(self._last_outcome_json)
            self.approved_replay_at.append(get_time())
        self.select_client(prev_key)
        self.session_authenticated = prev_auth
        return resp^

    def client_keys(self) -> List[Int]:
        var out = List[Int]()
        out.append(self.active_client_key)
        for i in range(len(self.client_sessions)):
            out.append(self.client_sessions[i].client_key)
        return out^

    def client_name_of(self, key: Int) -> String:
        if key == self.active_client_key:
            return self.client_name
        var si = self._find_stored(key)
        return self.client_sessions[si].client_name if si >= 0 else String("")

    def _structured(self) -> Bool:
        """Whether the active client negotiated `structuredContent` / `outputSchema` (>= 2025-06-18)."""
        return mcp_version_has_structured_content(self.protocol_version)

    def client_initialized(self, key: Int) -> Bool:
        if key == self.active_client_key:
            return self.initialized
        var si = self._find_stored(key)
        return self.client_sessions[si].initialized if si >= 0 else False

    def set_client_gate_mode(mut self, key: Int, mode: Int):
        var m = Self._sanitize_gate(mode)
        if key == self.active_client_key:
            self.gate_mode = m
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].gate_mode = m

    def allow_tool_once_for_client(mut self, key: Int, tool_name: String, args_json: String = ""):
        """One-shot grant for `key`. With `args_json` it only lets that exact call through; it always
        expires after `MCP_ONCE_GRANT_TTL_SEC`, so a forgotten grant cannot wave a later call through."""
        if tool_name.byte_length() == 0:
            return
        var grant = Self._grant_token(tool_name, args_json, get_time())
        if key == self.active_client_key:
            self.once_allow_tools.append(grant)
            return
        var si = self._find_stored(key)
        if si >= 0:
            self.client_sessions[si].once_allow_tools.append(grant)

    @staticmethod
    def _grant_token(tool_name: String, args_json: String, now: Float64) -> String:
        return mcp_grant_token(tool_name, args_json, now)

    def set_gate_mode(mut self, mode: Int):
        """Sets the gate for every client (and for clients that connect later)."""
        var m = Self._sanitize_gate(mode)
        self.default_gate_mode = m
        self.gate_mode = m
        for i in range(len(self.client_sessions)):
            self.client_sessions[i].gate_mode = m

    def allow_tool_once(mut self, tool_name: String, args_json: String = ""):
        if tool_name.byte_length() > 0:
            self.once_allow_tools.append(Self._grant_token(tool_name, args_json, get_time()))

    def allow_tool_session(mut self, tool_name: String):
        if tool_name.byte_length() > 0 and tool_name not in self.session_allow_tools:
            self.session_allow_tools.append(tool_name)

    def clear_session_allows(mut self):
        self.once_allow_tools.clear()
        self.session_allow_tools.clear()

    def _consume_gate_allowance(mut self, tool_name: String, is_mutating: Bool, args_json: String = "") -> Bool:
        if self._gate_bypass:
            return True
        if self.gate_mode == MCP_GATE_AUTO:
            return True
        if self.gate_mode == MCP_GATE_MUTATING and not is_mutating:
            return True
        if self.turn_allow:
            return True
        if tool_name in self.session_allow_tools:
            return True
        return mcp_consume_once_grant(self.once_allow_tools, tool_name, args_json, get_time())

    def _record_tool_event(mut self, var ev: McpToolEvent):
        ev.client_key = self.active_client_key
        ev.client_name = self.client_name
        ev.mcp_client_key = self.active_client_key
        ev.mcp_client_name = self.client_name
        if len(self.tool_events) >= MAX_MCP_TOOL_EVENTS:
            _ = self.tool_events.pop(0)
        self.tool_events.append(ev^)

    def peek_tool_event_count(self) -> Int:
        return len(self.tool_events)

    def take_tool_events(mut self) -> List[McpToolEvent]:
        var out = List[McpToolEvent]()
        swap(out, self.tool_events)
        return out^

    @staticmethod
    def _extract_auth_token(doc: JsonDocument) -> String:
        return mcp_extract_auth_token(doc)

    def _finish_gameplay_build(
        mut self,
        mut studio: FlintStudioState,
        compiled: Bool,
        build_ok: Bool,
        build_output: String,
        build_diags: List[Diagnostic],
        rel_so: String,
        abs_so: String,
    ) -> Tuple[Bool, String]:
        """Diagnostics JSON + hot-reload once a gameplay build is done (sync or async)."""
        var err_cnt = 0
        var warn_cnt = 0
        var diags_json = String("[")
        for di in range(len(build_diags)):
            ref d = build_diags[di]
            if d.severity == DIAG_ERROR:
                err_cnt += 1
            elif d.severity == DIAG_WARNING:
                warn_cnt += 1
            if di > 0:
                diags_json += ","
            diags_json += (
                '{"severity":'
                + json_quote(severity_label(d.severity))
                + ',"path":'
                + json_quote(d.path)
                + ',"line":'
                + String(d.line)
                + ',"col":'
                + String(d.col)
                + ',"message":'
                + json_quote(d.message)
                + "}"
            )
        diags_json += "]"

        if not build_ok:
            return (
                True,
                '{"ok":false,"compiled":false,"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + ',"output":'
                + json_quote(build_output)
                + "}",
            )

        if (
            studio.project_root.byte_length() == 0
            and self.workspace_root.byte_length() > 0
            and not studio.hot_reload_host.trust_policy.requires_sig_check()
        ):
            studio.configure_hot_reload_trust_policy(self.workspace_root)
        var reloaded = studio.load_gameplay_plugin(abs_so)
        if not reloaded:
            return (
                True,
                '{"ok":false,"compiled":'
                + ("true" if compiled else "false")
                + ',"reloaded":false,"so_path":'
                + json_quote(rel_so)
                + ',"error":'
                + json_quote(studio.hot_reload_host.last_error)
                + ',"error_count":'
                + String(err_cnt)
                + ',"warning_count":'
                + String(warn_cnt)
                + ',"diagnostics":'
                + diags_json
                + "}",
            )

        return (
            False,
            '{"ok":true,"compiled":'
            + ("true" if compiled else "false")
            + ',"reloaded":true,"so_path":'
            + json_quote(rel_so)
            + ',"reload_generation":'
            + String(studio.hot_reload_host.reload_generation)
            + ',"reload_ms":'
            + _fmt_json_f64(studio.hot_reload_host.last_reload_ms)
            + ',"error_count":'
            + String(err_cnt)
            + ',"warning_count":'
            + String(warn_cnt)
            + ',"diagnostics":'
            + diags_json
            + ',"state_hash":'
            + json_quote(String(studio.state_hash()))
            + "}",
        )

    @staticmethod
    def _first_arg_node(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> Int:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return -1
        var n0 = doc.object_get(args_node, k0)
        if n0 >= 0:
            return n0
        if k1.byte_length() > 0:
            var n1 = doc.object_get(args_node, k1)
            if n1 >= 0:
                return n1
        if k2.byte_length() > 0:
            var n2 = doc.object_get(args_node, k2)
            if n2 >= 0:
                return n2
        if k3.byte_length() > 0:
            var n3 = doc.object_get(args_node, k3)
            if n3 >= 0:
                return n3
        if k4.byte_length() > 0:
            var n4 = doc.object_get(args_node, k4)
            if n4 >= 0:
                return n4
        return -1

    @staticmethod
    def _first_str_arg5(
        doc: JsonDocument,
        args_node: Int,
        k0: String,
        k1: String = "",
        k2: String = "",
        k3: String = "",
        k4: String = "",
    ) -> String:
        if args_node < 0 or args_node >= len(doc.nodes) or doc.nodes[args_node].kind != 5:
            return String()
        var ks = [k0, k1, k2, k3, k4]
        for i in range(5):
            if ks[i].byte_length() == 0:
                continue
            var nd = doc.object_get(args_node, ks[i])
            if nd >= 0 and doc.nodes[nd].kind == 3:
                var s = doc.text(nd, "")
                if s.byte_length() > 0:
                    return s
        return String()

    @staticmethod
    def _parse_size_or_vec3(doc: JsonDocument, node: Int, fallback: Vec3) -> Tuple[Bool, Vec3]:
        if node < 0 or node >= len(doc.nodes):
            return (True, fallback)
        if doc.nodes[node].kind == 2:
            var s = Float32(doc.nodes[node].number)
            if not isfinite(s) or s <= Float32(0.0):
                return (False, fallback)
            return (True, Vec3(s, s, s))
        var vr = _parse_vec3_arg(doc, node, fallback)
        if not vr[0]:
            return (False, fallback)
        if vr[1].x <= Float32(0.0) or vr[1].y <= Float32(0.0) or vr[1].z <= Float32(0.0):
            return (False, fallback)
        return vr

    @staticmethod
    def _color_vec3_to_argb(c: Vec3) -> UInt32:
        var r = _clamp_color_u8(c.x)
        var g = _clamp_color_u8(c.y)
        var b = _clamp_color_u8(c.z)
        return pack_argb(r, g, b, 255)

    @staticmethod
    def _record_art_tx(
        mut studio: FlintStudioState,
        primary_id: Int,
        var affected: List[Int],
        var before_blob: List[UInt8],
        prev_ids: List[Int],
        prev_primary: Int,
        prev_anchor: Int,
        prev_cam_pos: Vec3,
        prev_cam_target: Vec3,
        prev_fov: Float32,
        var prev_env: StudioArtEnvState,
        label: String,
    ):
        studio._ensure_editor_ids()
        if studio._suppress_undo_record or studio.pie.mode != PIE_STOPPED:
            return
        var after_blob = studio._capture_world_blob()
        if len(before_blob) == 0 or len(after_blob) == 0:
            return
        var tx = EditorTransaction(TX_BATCH_EDIT, primary_id, label)
        tx.affected_ids = affected^
        tx.before_world_blob = before_blob^
        tx.after_world_blob = after_blob^
        tx.prev_selected_id = prev_primary
        tx.next_selected_id = studio.selected_entity_id
        tx.prev_selected_ids = prev_ids.copy()
        tx.next_selected_ids = studio.selected_entity_ids.copy()
        tx.prev_anchor_id = prev_anchor
        tx.next_anchor_id = studio.selection_anchor_id
        tx.changes_art_view = True
        tx.prev_cam_pos = prev_cam_pos
        tx.prev_cam_target = prev_cam_target
        tx.prev_fov_y_deg = prev_fov
        tx.next_cam_pos = studio.cam_pos
        tx.next_cam_target = studio.cam_target
        tx.next_fov_y_deg = studio.fov_y_deg
        tx.prev_art_env = prev_env^
        tx.next_art_env = studio.art_env.copy()
        studio._push_undo(tx^)
        studio.redo_stack.clear()
        studio.mark_dirty(True)

    def _dispatch_tool_call(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        self.tool_calls_handled += 1
        return self._dispatch_tool_call_inner(
            tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo=True
        )


    # ---- `McpSessionAuth` HMAC-SHA256 Anti-Replay Configuration ----

    def configure_hmac_auth(mut self, var auth: McpSessionAuth):
        """Enables mandatory FIPS 198-1 HMAC-SHA256 envelope & monotonic anti-replay verification."""
        self.session_auth = auth^
        self.hmac_auth_enabled = True
        self.session_authenticated = False
        self.last_auth_error = String("")

    def configure_hmac_secret(mut self, seed_entropy: UInt64 = 0, reject_replays: Bool = True):
        """Generates a fresh per-session ephemeral HMAC-SHA256 secret and enforces signed envelopes."""
        self.configure_hmac_auth(McpSessionAuth(seed_entropy, reject_replays))

    def configure_client_hmac_auth(mut self, client_key: Int, var auth: McpSessionAuth):
        """Configures isolated per-client HMAC-SHA256 auth on `client_key` without overwriting other clients."""
        if client_key == self.active_client_key:
            self.configure_hmac_auth(auth^)
            return
        var si = self._find_stored(client_key)
        if si < 0:
            var sess = McpClientSession(client_key, self.default_gate_mode)
            sess.session_auth = auth^
            sess.hmac_auth_enabled = True
            sess.session_authenticated = False
            self.client_sessions.append(sess^)
        else:
            self.client_sessions[si].session_auth = auth^
            self.client_sessions[si].hmac_auth_enabled = True
            self.client_sessions[si].session_authenticated = False

    def bind_client_director_session(
        mut self,
        client_key: Int,
        session_id: String,
        stage_id: Int,
        role: UInt8,
    ):
        """Binds a `DirectorGraph` `AgentSessionIdentity` to `client_key` for per-session tool authorization."""
        if client_key == self.active_client_key:
            self.director_session_id = session_id
            self.director_stage_id = stage_id
            self.director_role = role
            return
        var si = self._find_stored(client_key)
        if si < 0:
            var sess = McpClientSession(client_key, self.default_gate_mode)
            sess.director_session_id = session_id
            sess.director_stage_id = stage_id
            sess.director_role = role
            self.client_sessions.append(sess^)
        else:
            self.client_sessions[si].director_session_id = session_id
            self.client_sessions[si].director_stage_id = stage_id
            self.client_sessions[si].director_role = role

    def sync_director_auth_sessions(mut self, mut studio: FlintStudioState) -> Int:
        """Binds pooled authenticated `DirectorGraph` stage sessions in `studio.agent_runtime.acp_pool`
        onto real `McpServerV2` clients matched via `SO_PEERCRED` peer PID (and active stdio client),
        with zero synthetic `slot_key` bindings."""
        var count = 0
        var n_pool = len(studio.agent_runtime.acp_pool)
        var active_idx = studio.agent_runtime.active_pool_idx
        if active_idx < 0 or active_idx >= n_pool:
            active_idx = n_pool - 1
        if active_idx >= 0 and studio.agent_runtime.acp_pool[active_idx].session_id.byte_length() > 0:
            var sid = studio.agent_runtime.acp_pool[active_idx].session_id
            var st_id = studio.agent_runtime.acp_pool[active_idx].stage_id
            var role = studio.agent_runtime.acp_pool[active_idx].role
            self.configure_client_hmac_auth(
                self.active_client_key, studio.agent_runtime.acp_pool[active_idx].auth.clone_peer()
            )
            self.bind_client_director_session(self.active_client_key, sid, st_id, role)
            count += 1

        # Match live Unix socket clients via SO_PEERCRED `peer_pid` against spawned `acp_pool[idx]`
        # workers and `DirectorGraph` session identities.
        var matched_keys = List[Int]()
        var matched_slots = List[Int]()
        var matched_sids = List[String]()
        var matched_stages = List[Int]()
        var matched_roles = List[UInt8]()
        var d_opt = studio.app.resources.get_ptr[DirectorGraph]()
        for item in self.client_peer_pids.items():
            var ck = item.key
            var pid = item.value
            if pid <= 0:
                continue
            var slot_idx = studio.match_pool_slot_for_peer_pid(pid)
            if slot_idx >= 0 and slot_idx < len(studio.agent_runtime.acp_pool):
                matched_keys.append(ck)
                matched_slots.append(slot_idx)
                matched_sids.append(studio.agent_runtime.acp_pool[slot_idx].session_id)
                matched_stages.append(studio.agent_runtime.acp_pool[slot_idx].stage_id)
                matched_roles.append(studio.agent_runtime.acp_pool[slot_idx].role)
            elif d_opt:
                var di = d_opt.value()[unsafe_offset=0].find_session_by_pid(pid)
                if di >= 0:
                    ref d_id = d_opt.value()[unsafe_offset=0].sessions[di]
                    matched_keys.append(ck)
                    matched_slots.append(-1)
                    matched_sids.append(d_id.session_id)
                    matched_stages.append(d_id.stage_id)
                    matched_roles.append(d_id.role)
        for mi in range(len(matched_keys)):
            var ck = matched_keys[mi]
            var sidx = matched_slots[mi]
            if sidx >= 0 and sidx < len(studio.agent_runtime.acp_pool):
                self.configure_client_hmac_auth(ck, studio.agent_runtime.acp_pool[sidx].auth.clone_peer())
            self.bind_client_director_session(ck, matched_sids[mi], matched_stages[mi], matched_roles[mi])
            count += 1

        # Also flush any pending creative AssetIndex refresh triggered by `place_creative_result`
        # and persist to disk BEFORE clearing `creative_asset_index_dirty`.
        if studio.creative_asset_index_dirty and self.siglip:
            var root_dir = (
                studio.project_root
                if studio.project_root.byte_length() > 0
                else self.workspace_root
            )
            var runs_dir = root_dir + "/.flint/gen"
            try:
                var cache = canonical_siglip_cache_path(root_dir, self.siglip.value().name)
                var index = AssetIndex.open(cache, self.siglip.value())
                _ = index.update(self.siglip.value(), runs_dir)
                if index.save(cache):
                    studio.creative_asset_index_dirty = False
            except:
                pass

        studio.agent_runtime.has_pending_mcp_auth_binding = False
        self._has_new_peer_pid = False
        return count

    def disable_hmac_auth(mut self):
        """Disables HMAC envelope requirement (falls back to optional static `auth_token` dev mode)."""
        self.hmac_auth_enabled = False
        self.session_authenticated = self.auth_token.byte_length() == 0
        self.last_auth_error = String("")

    def peer_session_auth(self) -> McpSessionAuth:
        """Returns a peer `McpSessionAuth` sharing this server's ephemeral secret for client signing."""
        return self.session_auth.clone_peer()

    def is_hmac_authenticated(self) -> Bool:
        """True when HMAC-SHA256 envelope enforcement is active and the latest frame verified cleanly."""
        return (
            self.hmac_auth_enabled
            and self.hmac_verified_count > 0
            and self.last_auth_error.byte_length() == 0
        )

    # ---- `McpTransportHandler` Conformance ----

    def mcp_default_authed(self) -> Bool:
        return self.auth_token.byte_length() == 0 and (not self.hmac_auth_enabled)

    def mcp_set_client_peer_pid(mut self, key: Int, pid: Int):
        self.set_client_peer_pid(key, pid)

    def mcp_get_session_authenticated(self) -> Bool:
        return self.session_authenticated

    def mcp_set_session_authenticated(mut self, val: Bool):
        self.session_authenticated = val

    def mcp_select_client(mut self, key: Int):
        self.select_client(key)

    def mcp_forget_client(mut self, key: Int):
        self.forget_client(key)

    def mcp_handle_raw_frame(
        mut self,
        payload: List[UInt8],
        studio_ptr: Int,
        assets_ptr: Int,
        pool_ptr: Int,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        ref studio = Pointer[FlintStudioState, MutAnyOrigin](unsafe_from_address=studio_ptr)[unsafe_offset=0]
        ref assets = Pointer[AssetServer, MutAnyOrigin](unsafe_from_address=assets_ptr)[unsafe_offset=0]
        ref pool = Pointer[JobPool, MutAnyOrigin](unsafe_from_address=pool_ptr)[unsafe_offset=0]
        if studio.agent_runtime.has_pending_mcp_auth_binding or self._has_new_peer_pid:
            _ = self.sync_director_auth_sessions(studio)
            self._has_new_peer_pid = False
        return self._handle_request_bytes(payload, studio, assets, pool, has_renderer, ren_ptr)

    # ---- Modularized 4-Domain Studio MCP Tool Dispatch ----

    def submit_creative(mut self, mut studio: FlintStudioState, mut assets: AssetServer, mut pool: JobPool,
                        lane: CreativeWorkflow, title: String, options: String, background: Bool) raises -> String:
        var root = real_path(self.workspace_root)[1]
        var doc = model_inspector_json(options)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("Workflow options must be a JSON object")
        var id = _reserve(root)
        var relative = "creative/runs/"+id
        var dir = root+"/"+relative
        var name = title if title else lane.title
        save_creative_text(dir+"/request.json",'{"workflow":'+json_quote(lane.key)+',"title":'+json_quote(name)+',"options":'+json_text(doc,doc.root)+'}')
        _receipt(dir,"running",name,"")
        try:
            if not lane.tool:
                if background:
                    var exe = real_path("/proc/self/exe")
                    var args = List[String]()
                    args.append(exe[1])
                    args.append("--creative-worker")
                    args.append(root.copy())
                    args.append(id.copy())
                    if not studio.creative.process.start_argv(args,root,dir+"/worker.log"):
                        raise Error("Could not start native worker")
                    studio.creative.active_id = id.copy()
                else:
                    _ = run_creative_worker(root,id)
                return id
            var target = String("")
            var key = String("")
            if lane.key == "image" or lane.key == "multiview" or lane.key == "turntable":
                key = "output_path"
                target = "orbit.gif" if lane.key == "turntable" else "preview.png"
            elif lane.key == "mesh":
                key = "output_glb_path"
                target = "model.glb"
            elif lane.key == "scene-film":
                key = "output"
                target = "sequence"
            var input = model_inspector_json(_live_args(doc,key,relative+"/"+target))
            var result = self._dispatch_tool_call(lane.tool,input,input.root,studio,assets,pool,False,0)
            if result[0]:
                _receipt(dir,"failed",name,result[1])
            else:
                if lane.key == "blockout":
                    var base = studio.scene.save_flscnb_bytes(studio.app.world,studio.registry)
                    var snapshot = studio._compose_flscnb_with_art_meta(base)
                    if not snapshot[0] or not write_file_durable(dir+"/layout.flscnb",snapshot[1]):
                        raise Error("Could not save layout snapshot")
                    target = "layout.flscnb"
                if target and file_size(dir+"/"+target) < 0:
                    raise Error("The requested output is missing")
                _receipt(dir,"complete",name,target,result[1])
        except error:
            _receipt(dir,"failed",name,String(error))
        return id


    def _semantic_search(mut self, doc: JsonDocument, args_node: Int) -> Tuple[Bool, String]:
        var query = doc.text(doc.object_get(args_node, "query"), "")
        if query.byte_length() == 0:
            return (True, '{"ok":false,"error":"query is required"}')
        var k = max(1, min(100, doc.integer(doc.object_get(args_node, "k"), 8)))
        var do_update = doc.boolean(doc.object_get(args_node, "update_index"), True)
        var use_gpu = doc.boolean(doc.object_get(args_node, "use_gpu"), False)
        var raw_assets = doc.text(doc.object_get(args_node, "assets_dir"), ".")
        var raw_model = doc.text(doc.object_get(args_node, "model_dir"), "")
        var raw_cache = doc.text(doc.object_get(args_node, "cache_path"), "")
        var assets_dir: String
        var model_dir: String
        try:
            assets_dir = _sanitize_workspace_path(self.workspace_root, raw_assets, allow_root_dir=True)
            if raw_model.byte_length() > 0:
                model_dir = _sanitize_workspace_path(self.workspace_root, raw_model, allow_root_dir=False)
            else:
                model_dir = env_value("FLINT_SIGLIP_DIR")
        except e:
            return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
        if model_dir.byte_length() == 0:
            return (True, '{"ok":false,"error":"no model: pass model_dir inside workspace_root or set FLINT_SIGLIP_DIR"}')
        try:
            if not self.siglip or self.siglip_dir != model_dir:
                self.siglip = None
                self.siglip = SiglipModel.load(model_dir, use_gpu)
                self.siglip_dir = model_dir
            var cache: String
            if raw_cache.byte_length() > 0:
                cache = sanitize_output_path(self.workspace_root, raw_cache)
            else:
                cache = canonical_siglip_cache_path(self.workspace_root, self.siglip.value().name)
            var index = AssetIndex.open(cache, self.siglip.value())
            var rep_json = String("null")
            if do_update:
                var rep = index.update(self.siglip.value(), assets_dir)
                _ = index.save(cache)
                rep_json = (
                    '{"scanned":' + String(rep.scanned) + ',"embedded":' + String(rep.embedded)
                    + ',"cached":' + String(rep.reused) + ',"removed":' + String(rep.removed)
                    + ',"failed":' + String(rep.failed) + ',"seconds":' + String(rep.seconds) + "}"
                )
            var hits = index.search(self.siglip.value(), query, k)
            var arr = String("[")
            for i in range(len(hits)):
                if i > 0:
                    arr += ","
                arr += (
                    '{"path":' + json_quote(hits[i].path) + ',"kind":' + ('"glb"' if hits[i].kind == ASSET_GLB else '"png"')
                    + ',"probability":' + String(Float64(hits[i].prob)) + ',"logit":' + String(Float64(hits[i].logit)) + "}"
                )
            arr += "]"
            return (
                False,
                '{"ok":true,"model":' + json_quote(self.siglip.value().name) + ',"query":' + json_quote(query)
                + ',"assets":' + String(index.count()) + ',"index":' + rep_json + ',"results":' + arr + "}",
            )
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    def _dispatch_tool_call_inner(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        if is_anim_tool(tool_name):
            return dispatch_anim_tool(self.anim, self.workspace_root, tool_name, doc, args_node, studio)
        if is_gen_tool(tool_name):
            return dispatch_gen_tool(self.gen, self.workspace_root, tool_name, doc, args_node, studio)
        if tool_name == "assets.process_mesh":
            var raw_in = doc.text(doc.object_get(args_node, "input_glb_path"), "")
            var raw_out = doc.text(doc.object_get(args_node, "output_glb_path"), "")
            var kit = KitOptions(doc.text(doc.object_get(args_node, "op"), "stats"))
            kit.ratio = Float32(max(0.01, min(1.0, doc.number(doc.object_get(args_node, "ratio"), 0.5))))
            kit.target_vertices = max(0, doc.integer(doc.object_get(args_node, "target_vertices"), 0))
            kit.resolution = max(64, min(8192, doc.integer(doc.object_get(args_node, "resolution"), 1024)))
            kit.padding = max(0, min(16, doc.integer(doc.object_get(args_node, "padding"), 2)))
            var in_glb: String
            var out_mesh_glb = String("")
            try:
                in_glb = sanitize_output_path(self.workspace_root, raw_in)
                if raw_out.byte_length() > 0:
                    out_mesh_glb = sanitize_output_path(self.workspace_root, raw_out)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}")
            var kit_model = load_native_glb(in_glb)
            if len(kit_model.meshes) == 0:
                return (True, '{"ok":false,"error":' + json_quote("no meshes in " + in_glb) + "}")
            var kit_report: String
            try:
                kit_report = process_model(kit_model, kit)
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
            if out_mesh_glb.byte_length() > 0:
                var odir = parent_directory(out_mesh_glb)
                if odir.byte_length() > 0 and odir != ".":
                    _ = make_dirs(odir)
                if not write_native_glb(out_mesh_glb, kit_model):
                    return (True, '{"ok":false,"error":"failed to write output_glb_path"}')
            return (False, '{"ok":true,"output_glb_path":' + json_quote(out_mesh_glb) + ',"report":' + kit_report + "}")
        if tool_name == "assets.semantic_search":
            return self._semantic_search(doc, args_node)
        if tool_name == "creative.workflows":
            var rows = List[String]()
            for lane in creative_workflows():
                rows.append('{"workflow":'+json_quote(lane.key)+',"name":'+json_quote(lane.title)+',"defaults":'+lane.options+'}')
            return (False,'{"workflows":['+String(",").join(rows)+']}')
        if tool_name == "creative.run":
            var key = doc.text(doc.object_get(args_node,"workflow"))
            for lane in creative_workflows():
                if lane.key == key:
                    var opts = doc.object_get(args_node,"options")
                    try:
                        var id = self.submit_creative(studio,assets,pool,lane,doc.text(doc.object_get(args_node,"title")),json_text(doc,opts) if opts >= 0 else lane.options, False)
                        var receipt = parse_json(read_bytes(self.workspace_root+"/creative/runs/"+id+"/run.json"))
                        return (receipt.text(receipt.object_get(receipt.root,"state")) != "complete",'{"id":'+json_quote(id)+',"run":'+json_text(receipt,receipt.root)+'}')
                    except e:
                        return (True,'{"error":'+json_quote(String(e))+'}')
            return (True,'{"error":"Unknown creative workflow"}')
        if tool_name == "creative.place":
            var id = doc.text(doc.object_get(args_node, "id"))
            var step = doc.text(doc.object_get(args_node, "step"))
            try:
                studio.creative.refresh(self.workspace_root)
                if id not in studio.creative.runs:
                    raise Error("Unknown saved run")
                studio.creative.inspect(self.workspace_root, id)
                if step:
                    if step not in studio.creative.step_ids:
                        raise Error("Unknown production step")
                    for i in range(len(studio.creative.step_ids)):
                        if studio.creative.step_ids[i] == step:
                            studio.creative.step = i
                            studio.creative.inspect_step()
                            break
                var artifact = studio.creative.artifact
                if not artifact:
                    raise Error("This run has no completed artifact")
                var run_rel = "creative/runs/" + id + "/" + artifact
                _ = sanitize_output_path(self.workspace_root, run_rel)
                var eid = studio.place_creative_result(doc.integer(doc.object_get(args_node,"entity_id"),-1))
                var indexed = False
                if self.siglip and artifact.endswith(".glb"):
                    try:
                        var runs_dir = sanitize_output_path(self.workspace_root, "creative/runs")
                        var cache = canonical_siglip_cache_path(self.workspace_root, self.siglip.value().name)
                        var index = AssetIndex.open(cache, self.siglip.value())
                        _ = index.update(self.siglip.value(), runs_dir)
                        indexed = index.save(cache)
                    except:
                        indexed = False
                return (
                    False,
                    '{"ok":true,"entity_id":'
                    + String(eid)
                    + ',"asset_indexed":'
                    + ("true" if indexed else "false")
                    + "}",
                )
            except error:
                return (True, '{"ok":false,"error":'+json_quote(String(error))+'}')
        if tool_name == "creative.history":
            try:
                var dir = sanitize_output_path(self.workspace_root,"creative/runs")
                var rows = List[String]()
                for id in list_directory(dir):
                    var path = sanitize_output_path(self.workspace_root,"creative/runs/"+id+"/run.json")
                    if file_size(path) > 0:
                        var receipt = parse_json(read_bytes(path))
                        if receipt.valid:
                            rows.append('{"id":'+json_quote(id)+',"title":'+json_quote(receipt.text(receipt.object_get(receipt.root,"title")))+',"state":'+json_quote(receipt.text(receipt.object_get(receipt.root,"state")))+'}')
                return (False,'{"runs":['+String(",").join(rows)+']}')
            except e:
                return (True,'{"error":'+json_quote(String(e))+'}')
        if (
            tool_name == "ecs.query_entities"
            or tool_name == "ecs.inspect_components"
            or tool_name == "ecs.spawn_entity"
            or tool_name == "ecs.patch_components"
            or tool_name == "ecs.despawn_entity"
            or tool_name == "scene.save"
            or tool_name == "scene.load"
            or tool_name == "scene.set_entity_enabled"
            or tool_name == "entity.set_transform"
            or tool_name == "scene.batch_apply"
            or tool_name == "scene.inspect_semantic"
            or tool_name == "scene.solve_layout"
        ):
            return self._dispatch_ecs_scene_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "render.capture_viewport"
            or tool_name == "render.capture_multiview"
            or tool_name == "render.capture_turntable_gif"
            or tool_name == "render.inspect_gpu_frame"
            or tool_name == "render.configure_npr_cel"
            or tool_name == "render.trigger_post_fx"
            or tool_name == "render.set_atmosphere"
            or tool_name == "render.set_stylized_post"
            or tool_name == "render.unrender_fit"
            or tool_name == "render.certify_asset"
            or tool_name == "shader.compile_and_hotswap"
            or tool_name == "scene.set_mood"
            or tool_name == "material.assign"
            or tool_name == "material.create_procedural"
            or tool_name == "light.spawn"
            or tool_name == "camera.set_view"
            or tool_name == "procedural.generate_asset"
            or tool_name == "procedural.create_mesh"
            or tool_name == "procedural.eval_sdf"
            or tool_name == "procedural.biome_scatter"
            or tool_name == "studio.fit_material_from_image"
            or tool_name == "studio.publish_web"
            or tool_name == "studio.preview_neural_transition"
        ):
            return self._dispatch_art_procedural_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "assets.list_and_cook"
            or tool_name == "asset.revise_motion"
            or tool_name == "character.refine_and_qa"
            or tool_name == "vfx.compile_and_eval"
            or tool_name == "procedural.study_bake_and_qa"
            or tool_name == "studio.build_explainer_and_qa"
            or tool_name == "cad.build_and_export_step"
            or tool_name == "cad.import_step"
            or tool_name == "cad.assembly_step"
            or tool_name == "cad.cad_to_dxf_ortho"
            or tool_name == "anim.rig_pipe_eval"
            or tool_name == "ai.verify_and_arena_env"
            or tool_name == "mesh.analyze_and_repair"
            or tool_name == "studio.expert_prompt"
            or tool_name == "pbr.synth_weather_blend"
            or tool_name == "pbr.atlas_search"
            or tool_name == "mesh.benchmark_compare"
            or tool_name == "cad.dxf_diff_and_html"
            or tool_name == "cad.dxf_to_brep"
            or tool_name == "studio.render_programmatic_video"
            or tool_name == "studio.render_product_reel"
            or tool_name == "scene.import_sfm_poses"
            or tool_name == "assets.build_virtual_mesh"
            or tool_name == "asset.import"
            or tool_name == "asset.list"
            or tool_name == "prefab.spawn"
            or tool_name == "project.package"
        ):
            return self._dispatch_assets_cook_tool(
                tool_name, doc, args_node, studio, assets, pool, record_undo
            )
        if (
            tool_name == "physics.step_deterministic"
            or tool_name == "physics.raycast_query"
            or tool_name == "physics.trigger_events"
            or tool_name == "nav.bake"
            or tool_name == "nav.query_path"
            or tool_name == "anim.set_state"
            or tool_name == "audio.play"
            or tool_name == "tweaks.list"
            or tool_name == "tweaks.set"
            or tool_name == "studio.pie_control"
            or tool_name == "pie.inject_input"
            or tool_name == "pie.run_playtest"
            or tool_name == "studio.undo_redo"
            or tool_name == "code.build_hot_reload"
            or tool_name == "code.build_status"
            or tool_name == "code.diagnostics"
        ):
            return self._dispatch_code_pie_runtime_tool(
                tool_name, doc, args_node, studio, assets, pool, has_renderer, ren_ptr, record_undo
            )
        if (
            tool_name == "memory.read"
            or tool_name == "memory.write"
            or tool_name == "scene.diff_since"
            or tool_name == "director.plan"
            or tool_name == "director.step"
            or tool_name == "director.render_sequence"
            or tool_name == "director.scrub_and_capture"
            or tool_name == "studio.gate_define"
            or tool_name == "studio.ratchet_verify"
            or tool_name == "profiler.capture_frame_breakdown"
            or tool_name == "brush.configure_and_stroke"
            or tool_name == "brush.get_ai_region"
            or tool_name == "brush.csg_import_map"
            or tool_name == "brush.csg_audit"
            or tool_name == "brush.csg_export_recipe"
            or tool_name == "studio.generate_kimodo_motion"
            or tool_name == "ide.open"
            or tool_name == "world.build_recipe"
            or tool_name == "world.erode_terrain"
            or tool_name == "world.generate_wfc"
            or tool_name == "gameplay.configure_entity"
            or tool_name == "physics.make_destructible"
            or tool_name == "audio.configure_spatial"
            or tool_name == "audio.eval_cycles_pattern"
            or tool_name == "audio.inspect_spectrum_lufs"
            or tool_name == "studio.inspect_graph"
            or tool_name == "flook.set_wipe"
            or tool_name == "gym.control"
        ):
            return self._dispatch_studio2_tool(
                tool_name, doc, args_node, studio, has_renderer, ren_ptr
            )
        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_ecs_scene_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var ecs_r = dispatch_mcp_ecs_tool(
            tool_name, doc, args_node, self.workspace_root, self.active_client_key, self.client_name, studio, record_undo
        )
        if ecs_r[0]:
            return (ecs_r[1], ecs_r[2])

        # 37. scene.batch_apply (single EditorTransaction, atomic rollback on failure, single approval gate)
        if tool_name == "scene.batch_apply":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"scene.batch_apply requires PIE to be stopped (PIE is active)"}')
            var ops_node = Self._first_arg_node(doc, args_node, "ops", "operations", "actions", "commands", "steps")
            if ops_node < 0 or doc.nodes[ops_node].kind != 4:
                return (True, '{"ok":false,"error":"ops (or operations) array is required"}')
            var n_ops = doc.array_size(ops_node)
            if n_ops <= 0 or n_ops > 512:
                return (True, '{"ok":false,"error":"ops array must contain 1..512 operations"}')
            var batch_label = Self._first_str_arg5(doc, args_node, "label")
            if batch_label.byte_length() == 0:
                batch_label = "Batch Apply (" + String(n_ops) + " ops)"

            var before_blob = studio._capture_world_blob()
            if len(before_blob) == 0:
                return (True, '{"ok":false,"error":"failed to snapshot world state for batch transaction"}')
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_cam_pos = studio.cam_pos
            var prev_cam_target = studio.cam_target
            var prev_fov = studio.fov_y_deg
            var prev_env = studio.art_env.copy()
            var prev_proc_mats = _copy_proc_mat_dict(studio.proc_materials)

            var created_eids = List[Int]()
            var affected_eids = List[Int]()
            studio._suppress_undo_record = True
            var failed_idx = -1
            var failed_tool = String("")
            var failed_err = String("")

            for oi in range(n_ops):
                var op_node = doc.at(ops_node, oi)
                if op_node < 0 or doc.nodes[op_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation entry must be a JSON object"
                    break
                var op_tool = Self._first_str_arg5(doc, op_node, "tool", "name")
                if op_tool.byte_length() == 0:
                    failed_idx = oi
                    failed_err = "batch operation missing tool name"
                    break
                failed_tool = op_tool
                if not mcp_tool_allowed_in_batch(op_tool):
                    failed_idx = oi
                    failed_err = "tool not in scene.batch_apply allowlist: " + op_tool
                    break
                var op_args_node = Self._first_arg_node(doc, op_node, "arguments", "args", "params")
                if op_args_node >= 0 and doc.nodes[op_args_node].kind != 5:
                    failed_idx = oi
                    failed_err = "batch operation arguments must be a JSON object"
                    break
                var sub_res = self._dispatch_tool_call_inner(
                    op_tool,
                    doc,
                    op_args_node,
                    studio,
                    assets,
                    pool,
                    has_renderer,
                    ren_ptr,
                    record_undo=False,
                )
                if sub_res[0]:
                    failed_idx = oi
                    failed_err = sub_res[1]
                    var sb_bytes = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        sb_bytes.append(b)
                    var edoc = parse_json(sb_bytes)
                    if edoc.valid and edoc.root >= 0:
                        var emsg = edoc.text(edoc.object_get(edoc.root, "error"), "")
                        if emsg.byte_length() > 0:
                            failed_err = emsg
                    break
                if sub_res[1].byte_length() > 0:
                    var rb = List[UInt8](capacity=sub_res[1].byte_length())
                    for b in sub_res[1].as_bytes():
                        rb.append(b)
                    var rdoc = parse_json(rb)
                    if rdoc.valid and rdoc.root >= 0 and rdoc.nodes[rdoc.root].kind == 5:
                        var eid_n = rdoc.object_get(rdoc.root, "entity_id")
                        if eid_n >= 0 and rdoc.nodes[eid_n].kind == 2:
                            var ce = rdoc.integer(eid_n, -1)
                            if ce >= 0:
                                created_eids.append(ce)
                                affected_eids.append(ce)
                        var seid_n = rdoc.object_get(rdoc.root, "spawned_entity_id")
                        if seid_n >= 0 and rdoc.nodes[seid_n].kind == 2:
                            var se = rdoc.integer(seid_n, -1)
                            if se >= 0:
                                created_eids.append(se)
                                affected_eids.append(se)

            if failed_idx >= 0:
                _ = studio._restore_world_blob(before_blob)
                studio._restore_selection(prev_ids, prev_primary, prev_anchor)
                studio.fov_y_deg = prev_fov
                studio.look_at(prev_cam_pos, prev_cam_target)
                studio.art_env = prev_env^
                studio.apply_art_env_to_renderer()
                studio._sync_art_camera_to_render_plugin()
                studio.proc_materials = prev_proc_mats^
                studio._sync_compat_view()
                studio.invalidate_capture_cache()
                studio._suppress_undo_record = False
                return (
                    True,
                    '{"ok":false,"error":' + json_quote(failed_err)
                    + ',"failed_index":' + String(failed_idx)
                    + ',"failed_tool":' + json_quote(failed_tool)
                    + ',"rolled_back":true'
                    + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
                )

            studio._suppress_undo_record = False

            var primary_id = affected_eids[0] if len(affected_eids) > 0 else -1
            Self._record_art_tx(
                studio,
                primary_id,
                affected_eids^,
                before_blob^,
                prev_ids,
                prev_primary,
                prev_anchor,
                prev_cam_pos,
                prev_cam_target,
                prev_fov,
                prev_env^,
                batch_label,
            )
            studio.invalidate_capture_cache()

            var eids_json = String("[")
            for ei in range(len(created_eids)):
                if ei > 0:
                    eids_json += ","
                eids_json += String(created_eids[ei])
            eids_json += "]"
            return (
                False,
                '{"ok":true,"applied":' + String(n_ops)
                + ',"entity_ids":' + eids_json
                + ',"undo_depth":' + String(len(studio.undo_stack))
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_art_procedural_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var art_png = List[UInt8]()
        var art_r = dispatch_mcp_art_tool(
            tool_name,
            doc,
            args_node,
            self.workspace_root,
            self.suppress_stdio_on_gpu_init,
            art_png,
            self.proc_mesh_cache_keys,
            self.proc_mesh_cache_mat_ids,
            self.proc_mesh_cache_mesh_ids,
            studio,
            assets,
            has_renderer,
            ren_ptr,
            record_undo,
        )
        if len(art_png) > 0:
            _ = self._attach_inline_png(art_png)
        if art_r[0]:
            return (art_r[1], art_r[2])
        if tool_name == "studio.publish_web":
            return mcp_tool_studio_publish_web(doc, args_node, self.workspace_root, self.build_jobs, studio)
        if tool_name == "procedural.eval_sdf":
            return self._tool_procedural_eval_sdf(doc, args_node, studio, record_undo)
        if tool_name == "procedural.biome_scatter":
            return self._tool_procedural_biome_scatter(doc, args_node, studio, record_undo)
        if tool_name == "studio.fit_material_from_image":
            return self._tool_studio_fit_material_from_image(doc, args_node, studio, record_undo)
        if tool_name == "studio.preview_neural_transition":
            return self._tool_studio_preview_neural_transition(doc, args_node, studio)
        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _dispatch_assets_cook_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var asset_r = dispatch_mcp_assets_tool(tool_name, doc, args_node, self.workspace_root, studio)
        if asset_r[0]:
            return (asset_r[1], asset_r[2])
        # 7. assets.list_and_cook (strictly sandboxed inside `workspace_root`)
        if tool_name == "assets.list_and_cook":
            var raw_src_dir = doc.text(doc.object_get(args_node, "source_dir"), "")
            var raw_out_flpk = doc.text(doc.object_get(args_node, "output_flpk"), "")
            var raw_c_dir = doc.text(doc.object_get(args_node, "cache_dir"), DEFAULT_COOK_CACHE_DIR)
            var force_c = doc.boolean(doc.object_get(args_node, "force_recook"), False)

            var cook_json = String("null")
            if raw_out_flpk.byte_length() > 0 or raw_src_dir.byte_length() > 0:
                if raw_src_dir.byte_length() == 0 or raw_out_flpk.byte_length() == 0:
                    return (True, '{"ok":false,"error":"both source_dir and output_flpk are required when cooking"}')
                var src_dir: String
                var out_flpk: String
                var c_dir: String
                try:
                    src_dir = _sanitize_workspace_path(self.workspace_root, raw_src_dir, allow_root_dir=True)
                    out_flpk = sanitize_output_path(self.workspace_root, raw_out_flpk)
                    c_dir = _sanitize_workspace_path(self.workspace_root, raw_c_dir, allow_root_dir=False)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected cook path: " + String(e)) + "}")

                if self.active_client_key != 0:
                    # Socket clients cook in a child process so the editor's frame loop never stalls for a
                    # whole cook; `code.build_status` mounts the archive when it is done. Studio's own
                    # executable (`cook_helper_exe`, always present and built from the same cooker) is
                    # preferred; `<engine>/build/flint-pack --cook` is the fallback (it has no force flag).
                    var cargv = List[String]()
                    if self.cook_helper_exe.byte_length() > 0 and file_size(self.cook_helper_exe) > 0:
                        cargv.append(self.cook_helper_exe)
                        cargv.append(String(MCP_COOK_WORKER_FLAG))
                        cargv.append(src_dir)
                        cargv.append(out_flpk)
                        cargv.append(c_dir)
                        cargv.append("1" if force_c else "0")
                    elif not force_c:
                        var launcher_c = _resolve_flint_launcher_path()
                        var pack_bin = String("")
                        if launcher_c.byte_length() > 0:
                            pack_bin = parent_directory(parent_directory(launcher_c)) + "/build/flint-pack"
                        if pack_bin.byte_length() > 0 and file_size(pack_bin) > 0:
                            cargv.append(pack_bin)
                            cargv.append("--cook")
                            cargv.append(src_dir)
                            cargv.append(out_flpk)
                            cargv.append("--cache-dir")
                            cargv.append(c_dir)
                    if len(cargv) > 0:
                        var ws_cwd = self.workspace_root
                        return self._start_async_job(
                            MCP_PENDING_COOK, JOB_KIND_COOK, "assets.cook", cargv, ws_cwd,
                            raw_out_flpk, out_flpk, String(""),
                        )
                # In-process / stdio callers (no frame loop to protect) cook inline and get the report now.
                var rep = cook_workspace(src_dir, out_flpk, pool, cache_dir=c_dir, force_recook=force_c)
                if rep.ok:
                    _ = assets.mount_flpk(out_flpk)
                cook_json = _cook_report_json(rep)

            return (
                False,
                '{"ok":true,"mounted_archives":' + String(len(assets.mounts))
                + ',"live_meshes":' + String(assets.meshes.live_count)
                + ',"live_textures":' + String(assets.textures.live_count)
                + ',"resident_bytes":' + String(assets.total_resident_bytes())
                + ',"hot_reloads":' + String(assets.hot_reloads_applied)
                + ',"cook_report":' + cook_json + "}",
            )


        # 19. asset.import
        if tool_name == "asset.import":
            var raw_src = _first_str_arg(doc, args_node, "source_path", "src_path", "path")
            var raw_dst = _first_str_arg(doc, args_node, "dest_path", "rel_path", "target_path")
            if raw_src.byte_length() == 0:
                return (True, '{"ok":false,"error":"source_path or path is required"}')
            if _has_forbidden_path_bytes(raw_src):
                return (True, '{"ok":false,"error":"forbidden byte in source path"}')
            try:
                _ = _split_and_reject_dotdot(raw_src)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            if raw_dst.byte_length() == 0:
                if raw_src.startswith("/"):
                    return (True, '{"ok":false,"error":"dest_path is required when importing from absolute source_path"}')
                raw_dst = raw_src

            var abs_dst: String
            var rel_dst: String
            try:
                var san_dst = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dst, allow_root_dir=False)
                abs_dst = san_dst[0]
                rel_dst = san_dst[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")

            var lower_dst = FlintStudioState._ascii_lower(rel_dst)
            if not _is_supported_asset_ext(lower_dst):
                return (True, '{"ok":false,"error":' + json_quote("invalid destination asset extension: " + rel_dst) + "}")

            # The source must live in the workspace or in a directory the user allowed for imports
            # (`allow_import_dir` / `FLINT_MCP_IMPORT_DIRS`); it is opened one component at a time
            # with O_NOFOLLOW, so no symlink (anywhere on the path) can redirect the read.
            var abs_src: String
            var src_root = self.workspace_root
            if raw_src.startswith("/"):
                if _is_forbidden_abs_src(raw_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                abs_src = _normalize_abs_lexical(raw_src)
                if _is_forbidden_abs_src(abs_src) or _abs_path_has_hidden_segment(abs_src):
                    return (True, '{"ok":false,"error":"forbidden system source path rejected"}')
                var lower_src = FlintStudioState._ascii_lower(abs_src)
                if not _is_supported_asset_ext(lower_src):
                    return (True, '{"ok":false,"error":"invalid source asset extension"}')
                var ws_abs = self.workspace_root
                try:
                    ws_abs = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                var found_root = abs_src.startswith(_strip_trailing_slashes(ws_abs) + "/")
                if found_root:
                    src_root = ws_abs
                else:
                    for di in range(len(self.import_allow_dirs)):
                        ref ad = self.import_allow_dirs[di]
                        if abs_src.startswith(ad + "/") or ad == "/":
                            src_root = ad
                            found_root = True
                            break
                if not found_root:
                    return (
                        True,
                        '{"ok":false,"error":"source_path is outside the workspace and the import allow-list (FLINT_MCP_IMPORT_DIRS)"}',
                    )
            else:
                try:
                    var san_src = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_src, allow_root_dir=False)
                    abs_src = san_src[0]
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected source_path: " + String(e)) + "}")

            var src_read = read_agent_file(src_root, abs_src if raw_src.startswith("/") else raw_src, MCP_MAX_IMPORT_BYTES)
            if src_read[0] == SAFE_FS_MISSING:
                return (True, '{"ok":false,"error":"source asset file not found"}')
            if src_read[0] == SAFE_FS_NOT_REGULAR:
                return (True, '{"ok":false,"error":"source path must be a regular non-symlink file"}')
            if src_read[0] == SAFE_FS_TOO_LARGE:
                return (True, '{"ok":false,"error":"source asset is too large to import"}')
            if src_read[0] != SAFE_FS_OK:
                return (True, '{"ok":false,"error":' + json_quote("source_path rejected: " + src_read[2]) + "}")
            var raw_data = src_read[1].copy()
            var vres = FlintStudioState._validate_asset_payload(lower_dst, raw_data)
            if not vres[0]:
                return (True, '{"ok":false,"error":' + json_quote("asset validation failed: " + vres[1]) + "}")

            if abs_src != abs_dst:
                # Durable, confined replace: parents are created below the workspace without following
                # symlinks, then `.tmp` + fsync + rename + dir fsync, so a crash never leaves a torn asset.
                var dst_cp: ConfinedPath
                try:
                    dst_cp = resolve_confined_path(self.workspace_root, rel_dst)
                except e:
                    return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dest_path: " + String(e)) + "}")
                var wr = write_confined_durable_bytes(dst_cp, raw_data)
                if not wr[0]:
                    return (True, '{"ok":false,"error":' + json_quote("failed to write imported asset: " + wr[1]) + "}")

            if assets.loose_root.byte_length() == 0:
                assets.loose_root = self.workspace_root
            assets.index_loose_directory()
            _ = assets._hot_reload_path(rel_dst)
            var app_srv = studio.app.resources.get_ptr_mut[AssetServer]()
            if app_srv:
                if app_srv.value()[].loose_root.byte_length() == 0:
                    app_srv.value()[].loose_root = self.workspace_root
                app_srv.value()[].index_loose_directory()
                _ = app_srv.value()[]._hot_reload_path(rel_dst)
            studio.asset_browser_scanned = False

            var kind = FlintStudioState._asset_kind_for_ext(lower_dst)
            var aref = AssetRef.from_path(rel_dst, kind)
            return (
                False,
                '{"ok":true,"rel_path":' + json_quote(rel_dst)
                + ',"path":' + json_quote(rel_dst)
                + ',"bytes":' + String(len(raw_data))
                + ',"asset_ref":' + aref.write_json() + "}",
            )


        # 20. asset.list
        if tool_name == "asset.list":
            var raw_dir = doc.text(doc.object_get(args_node, "dir"), "assets")
            if raw_dir.byte_length() == 0:
                raw_dir = "assets"
            var abs_dir: String
            var rel_dir: String
            try:
                var san_dir = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_dir, allow_root_dir=True)
                abs_dir = san_dir[0]
                rel_dir = san_dir[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected dir: " + String(e)) + "}")

            if not is_directory(abs_dir, follow_symlinks=False):
                return (False, '{"ok":true,"count":0,"assets":[]}')

            var found_rels = List[String]()
            var dir_stack = List[String]()
            var rel_stack = List[String]()
            var depth_stack = List[Int]()
            dir_stack.append(abs_dir)
            rel_stack.append(rel_dir)
            depth_stack.append(0)
            while len(dir_stack) > 0:
                var cur_d = dir_stack.pop()
                var cur_r = rel_stack.pop()
                var cur_depth = depth_stack.pop()
                var names = list_directory(cur_d)
                for nm in names:
                    if (
                        nm == "."
                        or nm == ".."
                        or nm == ".git"
                        or nm == "build"
                        or nm == ".pixi"
                        or nm == "__pycache__"
                        or nm == ".agents"
                        or nm == "scenes"
                        or nm == "flint.toml"
                        or nm.endswith(".flmeta")
                    ):
                        continue
                    var full = cur_d + "/" + nm
                    if is_symlink(full):
                        continue
                    var rpath = (cur_r + "/" + nm) if cur_r.byte_length() > 0 else nm
                    if is_directory(full, follow_symlinks=False):
                        if cur_depth < 16:
                            dir_stack.append(full)
                            rel_stack.append(rpath)
                            depth_stack.append(cur_depth + 1)
                    else:
                        var low_nm = FlintStudioState._ascii_lower(nm)
                        if (
                            _is_supported_asset_ext(low_nm)
                            and not low_nm.endswith(".flscn")
                            and not low_nm.endswith(".flscnb")
                            and not low_nm.endswith(".flscene")
                        ):
                            found_rels.append(rpath)

            for i in range(1, len(found_rels)):
                var k = found_rels[i]
                var j = i - 1
                while j >= 0 and found_rels[j] > k:
                    found_rels[j + 1] = found_rels[j]
                    j -= 1
                found_rels[j + 1] = k

            var arr_json = String("[")
            for i in range(len(found_rels)):
                if i > 0:
                    arr_json += ","
                var rp = found_rels[i]
                var sz = file_size(self.workspace_root + "/" + rp)
                arr_json += (
                    '{"rel_path":' + json_quote(rp)
                    + ',"path":' + json_quote(rp)
                    + ',"bytes":' + String(max(0, sz)) + "}"
                )
            arr_json += "]"
            return (
                False,
                '{"ok":true,"count":' + String(len(found_rels))
                + ',"assets":' + arr_json + "}",
            )


        # 22. prefab.spawn
        if tool_name == "prefab.spawn":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"prefab.spawn requires PIE to be stopped (PIE is active)"}')
            var raw_pf = _first_str_arg(doc, args_node, "prefab_path", "path", "asset_path")
            if raw_pf.byte_length() == 0:
                return (True, '{"ok":false,"error":"prefab_path string is required"}')
            var p_node = doc.object_get(args_node, "position")
            var r_node = doc.object_get(args_node, "rotation")
            var s_node = doc.object_get(args_node, "scale")
            var p_res = _parse_vec3_arg(doc, p_node, Vec3(0.0, 0.0, 0.0))
            var r_res = _parse_quat_arg(doc, r_node, Quat(0.0, 0.0, 0.0, 1.0))
            var s_res = _parse_vec3_arg(doc, s_node, Vec3(1.0, 1.0, 1.0))
            if not (p_res[0] and r_res[0] and s_res[0]):
                return (True, '{"ok":false,"error":"invalid transform argument in prefab.spawn"}')

            var abs_pf: String
            var rel_pf: String
            try:
                var san_pf = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_pf, allow_root_dir=False)
                abs_pf = san_pf[0]
                rel_pf = san_pf[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected prefab_path: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_pf)
            if not ls[0] or (ls[1] & _S_IFMT) != UInt32(0o100000):
                return (True, '{"ok":false,"error":"prefab file not found"}')
            var raw_bytes = read_bytes(abs_pf)
            if len(raw_bytes) == 0:
                return (True, '{"ok":false,"error":"empty prefab file"}')
            var pf: Prefab
            try:
                pf = load_flprefab_bytes(raw_bytes)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("invalid .flprefab payload: " + String(e)) + "}")
            if len(pf.nodes) == 0:
                return (True, '{"ok":false,"error":"prefab contains zero nodes"}')

            var before_blob = studio._capture_world_blob()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var spawned: List[Entity]
            try:
                spawned = pf.instantiate(studio.app.world, studio.registry)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("prefab instantiate failed: " + String(e)) + "}")
            if len(spawned) == 0:
                return (True, '{"ok":false,"error":"prefab instantiated zero entities"}')

            var pf_ref = AssetRef.from_path(rel_pf, ASSET_KIND_RAW)
            var aff = List[Int]()
            var eids_json = String("[")
            for si in range(len(spawned)):
                var se = spawned[si]
                var seid = Int(se.index)
                aff.append(seid)
                if si > 0:
                    eids_json += ","
                eids_json += String(seid)
                var nname = pf.nodes[si].name if si < len(pf.nodes) else (pf.name + "_" + String(si))
                if not studio.app.world.has[StudioEntityMetaComponent](se):
                    _ = studio.app.world.insert[StudioEntityMetaComponent](se, StudioEntityMetaComponent(name=nname))
                if not studio.app.world.has[StudioStyleComponent](se):
                    _ = studio.app.world.insert[StudioStyleComponent](se, StudioStyleComponent())
                if si < len(pf.nodes) and pf.nodes[si].parent_slot < 0:
                    var lt_opt = studio.app.world.get_ptr_mut[LocalTransform](se)
                    if lt_opt:
                        if p_node >= 0:
                            lt_opt.value()[unsafe_offset=0].translation = p_res[1]
                        if r_node >= 0:
                            lt_opt.value()[unsafe_offset=0].rotation = r_res[1]
                        if s_node >= 0:
                            lt_opt.value()[unsafe_offset=0].scale = s_res[1]
                    else:
                        _ = studio.app.world.insert[LocalTransform](se, LocalTransform(p_res[1], r_res[1], s_res[1]))
                var lt_cur = studio.app.world.get[LocalTransform](se) if studio.app.world.has[LocalTransform](se) else LocalTransform()
                var gt_cur = GlobalTransform.from_local(lt_cur)
                if not studio.app.world.has[GlobalTransform](se):
                    _ = studio.app.world.insert[GlobalTransform](se, gt_cur.copy())
                if not studio.app.world.has[PrevGlobalTransform](se):
                    _ = studio.app.world.insert[PrevGlobalTransform](se, PrevGlobalTransform(gt_cur^))
                if si == 0:
                    var pf_cur = studio.app.world.get_ptr_mut[PrefabInstanceComponent](se)
                    if pf_cur:
                        pf_cur.value()[unsafe_offset=0].prefab_ref = pf_ref.copy()
                    else:
                        _ = studio.app.world.insert[PrefabInstanceComponent](se, PrefabInstanceComponent(pf.name, pf_ref.copy(), 0))
            eids_json += "]"

            var root_eid = Int(spawned[0].index)
            studio._sync_ecs_and_physics()
            studio._record_world_tx(
                TX_SPAWN_ENTITY, root_eid, aff^, before_blob^, prev_ids, prev_primary, prev_anchor, "MCP Spawn Prefab " + pf.name
            )
            return (
                False,
                '{"ok":true,"entity_id":' + String(root_eid)
                + ',"entity_ids":' + eids_json
                + ',"name":' + json_quote(pf.name)
                + ',"prefab_path":' + json_quote(rel_pf)
                + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
            )


        # 27. project.package
        if tool_name == "project.package":
            if studio.pie.mode != PIE_STOPPED:
                return (True, '{"ok":false,"error":"project.package requires PIE to be stopped (PIE is active)"}')
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var raw_out = String("dist/package")
            var out_node = doc.object_get(args_node, "output_dir") if args_node >= 0 else -1
            if out_node < 0 and args_node >= 0:
                out_node = doc.object_get(args_node, "out_dir")
            if out_node >= 0:
                if doc.nodes[out_node].kind != 3:
                    return (True, '{"ok":false,"error":"output_dir must be a string"}')
                raw_out = doc.text(out_node, "")
                if raw_out.byte_length() == 0:
                    return (True, '{"ok":false,"error":"output_dir must be non-empty"}')

            var abs_out: String
            var rel_out: String
            try:
                var san = _sanitize_workspace_rel_and_abs(self.workspace_root, raw_out, allow_root_dir=False)
                abs_out = san[0]
                rel_out = san[1]
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected output_dir: " + String(e)) + "}")

            var ls = _lstat_mode_uid(abs_out)
            if ls[0] and (ls[1] & _S_IFMT) != _S_IFDIR:
                return (True, '{"ok":false,"error":"output_dir exists and is not a directory"}')

            var profile = String("")
            var prof_node = doc.object_get(args_node, "profile") if args_node >= 0 else -1
            if prof_node >= 0:
                if doc.nodes[prof_node].kind != 3:
                    return (True, '{"ok":false,"error":"profile must be a string"}')
                profile = doc.text(prof_node, "")
                if profile.byte_length() > 0 and not FlintStudioState._is_valid_profile_name(profile):
                    return (True, '{"ok":false,"error":"invalid profile name"}')

            var loose_assets = False
            var loose_node = doc.object_get(args_node, "loose_assets") if args_node >= 0 else -1
            if loose_node >= 0:
                if doc.nodes[loose_node].kind != 1:
                    return (True, '{"ok":false,"error":"loose_assets must be a boolean"}')
                loose_assets = doc.boolean(loose_node, False)

            var target = String("")
            var tgt_node = doc.object_get(args_node, "target") if args_node >= 0 else -1
            if tgt_node >= 0:
                if doc.nodes[tgt_node].kind != 3:
                    return (True, '{"ok":false,"error":"target must be a string"}')
                target = doc.text(tgt_node, "")
                if target.byte_length() > 0:
                    if profile.byte_length() > 0:
                        return (True, '{"ok":false,"error":"cannot specify both profile and target"}')
                    if _has_forbidden_path_bytes(target) or target.startswith("-") or target.startswith("/") or target.find("..") >= 0:
                        return (True, '{"ok":false,"error":"invalid target"}')
                    var is_shorthand = (
                        target == "spark"
                        or target == "world"
                        or target == "studio"
                        or target == "cycles"
                        or target == "kms"
                        or target == "kms3d"
                    )
                    if not is_shorthand:
                        try:
                            _ = _sanitize_workspace_rel_and_abs(self.workspace_root, target, allow_root_dir=False)
                        except e:
                            return (True, '{"ok":false,"error":' + json_quote("invalid target: " + String(e)) + "}")

            var extra = (
                ',"profile":' + json_quote(profile)
                + ',"loose_assets":' + ("true" if loose_assets else "false")
            )
            if self.active_client_key != 0:
                # Socket clients: same `tools/flint.sh package` run, in the background.
                var proj = studio.project_root if studio.project_root.byte_length() > 0 else env_value("FLINT_STUDIO_PROJECT")
                while proj.byte_length() > 1 and proj.endswith("/"):
                    var proj_trim = String(proj[byte = 0 : proj.byte_length() - 1])
                    proj = proj_trim^
                if proj.byte_length() == 0 or not is_directory(proj):
                    return (True, '{"ok":false,"error":"no valid project_root is open"}')
                if target.byte_length() == 0 and file_size(proj + "/flint.toml") < 0:
                    return (True, '{"ok":false,"error":' + json_quote("project flint.toml not found in " + proj) + "}")
                var launcher = _resolve_flint_launcher_path()
                if launcher.byte_length() == 0:
                    return (True, '{"ok":false,"error":"could not locate tools/flint.sh launcher"}')
                var pargv = List[String]()
                pargv.append("/bin/bash")
                pargv.append(launcher)
                pargv.append("package")
                pargv.append("--out")
                pargv.append(abs_out)
                if profile.byte_length() > 0:
                    pargv.append("--profile")
                    pargv.append(profile)
                if loose_assets:
                    pargv.append("--loose-assets")
                if target.byte_length() > 0:
                    pargv.append("--target")
                    pargv.append(target)
                return self._start_async_job(
                    MCP_PENDING_PACKAGE, JOB_KIND_TASK, "project.package", pargv, proj, rel_out, abs_out, extra
                )

            var res = studio.package_project(
                output_dir=abs_out,
                profile=profile,
                loose_assets=loose_assets,
                target=target,
            )
            if not res[0]:
                return (True, '{"ok":false,"error":' + json_quote(res[1]) + "}")
            return (False, self._package_result_json(studio, abs_out, rel_out, extra))

        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")


    def _dispatch_code_pie_runtime_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool = False,
        ren_ptr: Int = 0,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        # 28. code.build_hot_reload
        if tool_name == "code.build_hot_reload":
            if args_node >= 0 and doc.nodes[args_node].kind != 5:
                return (True, '{"ok":false,"error":"arguments must be a JSON object"}')

            var reload_only = False
            if args_node >= 0:
                var ro_node = doc.object_get(args_node, "reload_only")
                if ro_node >= 0:
                    if doc.nodes[ro_node].kind != 1:
                        return (True, '{"ok":false,"error":"reload_only must be a boolean"}')
                    reload_only = doc.boolean(ro_node, False)

            var raw_entry = _first_str_arg(doc, args_node, "entry_path", "entry", "source_path")
            if raw_entry.byte_length() == 0:
                raw_entry = String("src/gameplay.mojo")
            var raw_so = _first_str_arg(doc, args_node, "output_so", "so_path", "output_path")
            if raw_so.byte_length() == 0:
                raw_so = String("build/gameplay.so")

            var abs_entry: String
            var abs_so: String
            var rel_so: String
            try:
                abs_entry = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_entry, allow_root_dir=False
                )[0]
                var so_san = _sanitize_workspace_rel_and_abs(
                    self.workspace_root, raw_so, allow_root_dir=False
                )
                abs_so = so_san[0]
                rel_so = so_san[1]
            except e:
                return (
                    True,
                    '{"ok":false,"error":' + json_quote("sandbox rejected path: " + String(e)) + "}",
                )
            # Only build products are written or loaded: a `.so` under `build/`, compiled from a `.mojo`
            # source. Anything else would let a tool call overwrite workspace files (or the toolchain)
            # with compiler output, or `dlopen` an arbitrary library.
            if not rel_so.startswith("build/") or not rel_so.endswith(".so"):
                return (True, '{"ok":false,"error":"output_so must be a .so file under build/"}')
            if not reload_only and not raw_entry.endswith(".mojo"):
                return (True, '{"ok":false,"error":"entry_path must be a .mojo source file"}')

            var opt_level = _first_str_arg(doc, args_node, "opt_level")
            if opt_level.byte_length() == 0:
                opt_level = String("-O1")
            if opt_level != "-O0" and opt_level != "-O1" and opt_level != "-O2" and opt_level != "-O3":
                return (True, '{"ok":false,"error":"opt_level must be one of -O0, -O1, -O2, -O3"}')

            var compiled = False
            var build_ok = True
            var build_output = String("")
            var build_diags = List[Diagnostic]()

            if not reload_only:
                if file_size(abs_entry) <= 0:
                    return (
                        True,
                        '{"ok":false,"compiled":false,"reloaded":false,"error":'
                        + json_quote("entry file not found: " + raw_entry)
                        + "}",
                    )
                var so_parent = parent_directory(abs_so)
                if so_parent.byte_length() > 0 and so_parent != ".":
                    _ = make_dirs(so_parent)
                # The compiler job starts in the downstream project. Resolve the
                # engine checkout in the Studio process before handing paths to it.
                var launcher = _resolve_flint_launcher_path()
                var engine_root = parent_directory(parent_directory(launcher)) if launcher else String(".")
                var engine_src = _realpath_existing(engine_root + "/src")
                if not engine_src[0] or not is_directory(engine_src[1] + "/flint"):
                    engine_src = _realpath_existing("src")
                # The agent may only *name* the toolchain: any other `compiler` value would let a tool call
                # exec an arbitrary binary (`make`, `/usr/bin/env`, ...). The real binary comes from the
                # user's environment (`FLINT_MOJO_BIN`) or the workspace / engine pixi env.
                var req_compiler = _first_str_arg(doc, args_node, "compiler")
                if req_compiler.byte_length() > 0 and req_compiler != "mojo":
                    return (True, '{"ok":false,"error":"compiler must be \\"mojo\\" (other executables are not allowed)"}')
                var compiler = env_now("FLINT_MOJO_BIN")
                if compiler.byte_length() == 0:
                    var ws_mojo = self.workspace_root + "/.pixi/envs/default/bin/mojo"
                    var engine_mojo = _realpath_existing(engine_root + "/.pixi/envs/default/bin/mojo")
                    var cwd_mojo = _realpath_existing(".pixi/envs/default/bin/mojo")
                    if self.workspace_root.byte_length() > 0 and file_size(ws_mojo) > 0:
                        compiler = ws_mojo
                    elif engine_mojo[0]:
                        compiler = engine_mojo[1]
                    elif cwd_mojo[0]:
                        compiler = cwd_mojo[1]
                    else:
                        compiler = String("mojo")
                if _has_forbidden_path_bytes(compiler):
                    return (True, '{"ok":false,"error":"invalid compiler path"}')

                var inc = List[String]()
                var proj_root = self.workspace_root
                try:
                    proj_root = _resolve_workspace_root(self.workspace_root)[0]
                except:
                    pass
                inc.append(proj_root + "/src")
                if engine_src[0] and is_directory(engine_src[1] + "/flint") and proj_root + "/src" != engine_src[1]:
                    inc.append(engine_src[1])

                # Socket clients default to an async build: the UI thread must not stall for a whole
                # compile. The call returns a `build_id`; `code.build_status` finishes the reload.
                # A socket client can never ask for a blocking build: `async:false` would freeze the
                # editor for the whole compile. Only the in-process / stdio client may build inline.
                var want_async = self.active_client_key != 0
                if args_node >= 0 and self.active_client_key == 0:
                    var as_node = doc.object_get(args_node, "async")
                    if as_node >= 0:
                        if doc.nodes[as_node].kind != 1:
                            return (True, '{"ok":false,"error":"async must be a boolean"}')
                        want_async = doc.boolean(as_node, want_async)
                if want_async:
                    if len(self.pending_build_ids) >= MCP_MAX_PENDING_BUILDS:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"too many builds in flight; poll code.build_status first"}')
                    var ajid = self.build_jobs.start_gameplay_so_build(
                        proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                    )
                    if ajid < 0:
                        return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                    self.pending_build_ids.append(ajid)
                    self.pending_build_rel_so.append(rel_so)
                    self.pending_build_abs_so.append(abs_so)
                    self.pending_build_deadline.append(get_time() + MCP_ASYNC_BUILD_TIMEOUT_SEC)
                    self.pending_build_owner.append(self.active_client_key)
                    self.pending_build_kind.append(MCP_PENDING_GAMEPLAY_BUILD)
                    self.pending_build_extra.append(String(""))
                    return (
                        False,
                        '{"ok":true,"pending":true,"build_id":' + String(ajid)
                        + ',"so_path":' + json_quote(rel_so) + ',"poll":"code.build_status"}',
                    )
                var runner = JobRunner()
                var jid = runner.start_gameplay_so_build(
                    proj_root, abs_entry, abs_so, inc, compiler=compiler, opt_flag=opt_level, werror=True
                )
                if jid < 0:
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"failed to start mojo build"}')
                var deadline = get_time() + 60.0
                var finished = False
                while get_time() < deadline:
                    var done_ids = runner.poll_all()
                    if len(done_ids) > 0:
                        finished = True
                        break
                    _ = external_call["usleep", Int32](UInt32(10000))
                if not finished:
                    _ = runner.cancel(jid)
                    return (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"gameplay.so build timed out after 60s"}')
                var jidx = runner.find_index(jid)
                if jidx >= 0:
                    build_ok = runner.jobs[jidx].state == JOB_SUCCEEDED
                    build_output = runner.jobs[jidx].output_text()
                    build_diags = runner.jobs[jidx].diagnostics.copy()
                compiled = build_ok
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, build_diags)

            return self._finish_gameplay_build(studio, compiled, build_ok, build_output, build_diags, rel_so, abs_so)


        # 28b. code.build_status (async `code.build_hot_reload`)
        if tool_name == "code.build_status":
            var bid_parsed = _parse_strict_json_int(doc, doc.object_get(args_node, "build_id") if args_node >= 0 else -1)
            if not bid_parsed[0]:
                return (True, '{"ok":false,"error":"build_id must be an integer"}')
            var bid = bid_parsed[1]
            # A build belongs to the client that started it: others see it as unknown.
            var done_res = self.finished_build_results.get(bid, String(""))
            if done_res.byte_length() > 0 and self.finished_build_owner.get(bid, -1) == self.active_client_key:
                return (self.finished_build_failed.get(bid, False), done_res)
            var pi = -1
            for k in range(len(self.pending_build_ids)):
                if self.pending_build_ids[k] == bid and self.pending_build_owner[k] == self.active_client_key:
                    pi = k
            if pi < 0:
                return (True, '{"ok":false,"error":"unknown build_id","build_id":' + String(bid) + "}")
            _ = self.build_jobs.poll_all()
            var bj = self.build_jobs.find_index(bid)
            var running = bj >= 0 and self.build_jobs.jobs[bj].is_running()
            if running and get_time() < self.pending_build_deadline[pi]:
                return (
                    False,
                    '{"ok":true,"pending":true,"build_id":' + String(bid)
                    + ',"elapsed_s":' + _fmt_json_f64(self.build_jobs.jobs[bj].elapsed_sec()) + "}",
                )
            var rel_so_b = self.pending_build_rel_so[pi]
            var abs_so_b = self.pending_build_abs_so[pi]
            var kind_b = self.pending_build_kind[pi]
            var extra_b = self.pending_build_extra[pi]
            self._pop_pending(pi)
            var res: Tuple[Bool, String]
            if running:
                # Cancel is non-blocking; `tick_builds` keeps reaping the group until it is gone.
                _ = self.build_jobs.cancel(bid)
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"job timed out"}')
            elif bj < 0:
                res = (True, '{"ok":false,"compiled":false,"reloaded":false,"error":"build job lost"}')
            elif kind_b == MCP_PENDING_PACKAGE:
                var p_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                if p_ok and file_size(abs_so_b + "/run.sh") > 0:
                    res = (False, self._package_result_json(studio, abs_so_b, rel_so_b, extra_b))
                else:
                    var p_out = self.build_jobs.jobs[bj].output_text()
                    var p_tail = String(p_out[byte = max(0, p_out.byte_length() - 2048) : p_out.byte_length()]) if p_out.byte_length() > 0 else String("")
                    var p_msg = "package failed (exit " + String(self.build_jobs.jobs[bj].exit_code) + ")" if not p_ok else String("package finished without executable run.sh")
                    res = (True, '{"ok":false,"error":' + json_quote(p_msg) + ',"log_tail":' + json_quote(p_tail) + "}")
            elif kind_b == MCP_PENDING_COOK:
                var c_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var c_out = self.build_jobs.jobs[bj].output_text()
                var c_tail = String(c_out[byte = max(0, c_out.byte_length() - 2048) : c_out.byte_length()]) if c_out.byte_length() > 0 else String("")
                if c_ok:
                    _ = assets.mount_flpk(abs_so_b)
                var c_rep = _extract_cook_report_fields(c_out)
                res = (
                    not c_ok,
                    '{"ok":' + ("true" if c_ok else "false")
                    + ',"cook_report":{"ok":' + ("true" if c_ok else "false") + c_rep
                    + ',"output_flpk":' + json_quote(rel_so_b) + ',"log_tail":' + json_quote(c_tail) + "}"
                    + ',"mounted_archives":' + String(len(assets.mounts)) + "}",
                )
            else:
                var b_ok = self.build_jobs.jobs[bj].state == JOB_SUCCEEDED
                var b_out = self.build_jobs.jobs[bj].output_text()
                var b_diags = self.build_jobs.jobs[bj].diagnostics.copy()
                self.diagnostics_store.replace_source(DIAG_SRC_BUILD, b_diags)
                res = self._finish_gameplay_build(studio, b_ok, b_ok, b_out, b_diags, rel_so_b, abs_so_b)
            self._remember_build_result(bid, res[0], res[1])
            # The result is remembered above; the finished job (and its output buffer) goes now.
            if not running:
                _ = self.build_jobs.remove(bid)
            return res



        var rt_png = List[UInt8]()
        var rt_r = dispatch_mcp_runtime_tool(
            tool_name,
            doc,
            args_node,
            self.workspace_root,
            self.suppress_stdio_on_gpu_init,
            self.active_client_key,
            self.trigger_event_cursor,
            self.diagnostics_store,
            self.build_jobs,
            rt_png,
            studio,
            assets,
            pool,
            has_renderer,
            ren_ptr,
            record_undo,
        )
        if len(rt_png) > 0:
            _ = self._attach_inline_png(rt_png)
        if rt_r[0]:
            return (rt_r[1], rt_r[2])
        return (True, '{"ok":false,"error":' + json_quote("unknown tool: " + tool_name) + "}")

    def _evaluate_agent_recipe(mut self, source: String, resolution: Int) raises -> ModelAssembly:
        if is_model_assembly(source):
            return evaluate_assembly_cached(source, resolution, 40, self.model_part_cache)
        return evaluate_model_source(source, resolution, 40)

    def _model_proof(self, mut built: ModelAssembly, view: String) raises -> String:
        var encoded = encode_native_glb(built.model)
        var model = parse_native_glb(encoded)
        if len(model.meshes) != len(built.model.meshes) or len(model.nodes) != len(built.model.nodes):
            raise Error("candidate GLB could not be reopened for review")
        var png = render_model_contact_sheet(model) if view == "sheet" else render_model_material_preview(model)
        var path = "captures/model/" + revision_digest(png) + ".png"
        publish_revision_artifact(self.workspace_root, path, png)
        return path

    @no_inline
    def _model_declaration_call(
        mut self, mode: String, doc: JsonDocument, args: Int, mut studio: FlintStudioState,
        target: Int, source: String, path: String, resolution: Int, revision: String, record_undo: Bool,
    ) raises -> Tuple[Bool, String]:
        if target < 0:
            raise Error("a named model operation requires target_editor_id")
        for name in doc.nodes[args].keys:
            if (name != "mode" and name != "target_editor_id" and name != "kind" and name != "key"
                and name != "offset" and name != "field" and name != "value" and name != "proof"
                and name != "expected_revision" and name != "preview_token" and name != "preview_revision" and name != "rebase_subject_revision"):
                raise Error("unexpected named model argument: " + name)
        var kind = doc.text(doc.object_get(args, "kind"), "placement")
        var key = doc.text(doc.object_get(args, "key"))
        var offset = 0
        if doc.object_get(args, "offset") >= 0:
            var parsed = _parse_strict_json_int(doc, doc.object_get(args, "offset"))
            if not parsed[0] or parsed[1] < 0 or parsed[1] > 2048:
                raise Error("offset must be an integer in 0..2048")
            offset = parsed[1]
        if mode == "read" and not key and kind == "placement":
            var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
            var picked = studio.resolve_entity(studio.slot_for_editor_id(UInt64(id[1])))
            key = studio.app.world.get_ptr[StudioModelSource](picked).value()[].key.copy()
        var decl = read_model_declaration(source, kind, key, offset, read_member=mode == "read")
        var identity = ',"kind":' + json_quote(kind) + ',"key":' + json_quote(key)
        var end = decl.body_end if kind == "part" else decl.start + decl.line.byte_length()
        if end < decl.start:
            raise Error("incomplete model declaration")
        var subject_revision = String(FlintStudioState._hash_str_u64(String(source[byte=decl.start:end])))
        var current = ',"revision":' + json_quote(revision) + ',"subject_revision":' + json_quote(subject_revision) + identity
        if mode == "read":
            return (False, '{"ok":true' + current + decl.evidence + "}")
        var field = doc.text(doc.object_get(args, "field"))
        var value = doc.object_get(args, "value")
        var expected = doc.text(doc.object_get(args, "expected_revision"))
        var proposed = doc.text(doc.object_get(args, "preview_revision"))
        var token = doc.text(doc.object_get(args, "preview_token"))
        if value < 0 or not expected:
            raise Error("patch requires field, value and expected_revision")
        var changed: String
        var next: String
        if field == "geometry":
            next = decl.geometry_edit(source, doc.text(value))
            changed = doc.text(value)
        else:
            changed = decl.edit(field, doc, value)
            next = String(source[byte=0:decl.start]) + changed + String(source[byte=decl.start + decl.line.byte_length():])
        var next_rev = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + path + "\n" + next))
        if mode == "preview_patch" and revision != expected and doc.text(doc.object_get(args, "rebase_subject_revision")) == subject_revision:
            expected = revision.copy()
        var signature = String(studio.editor_id_of(target)) + "|" + kind + "|" + key + "|" + field + "|" + json_text(doc, value) + "|" + expected + "|" + next_rev
        var receipt = String(FlintStudioState._hash_str_u64(signature))
        var commit = mode == "apply_patch"
        if commit and (not proposed or not token):
            raise Error("apply_patch requires preview_revision and preview_token from preview_patch")
        if revision != expected:
            if commit and revision == proposed and next == source and receipt == token:
                return (False, '{"ok":true,"already_applied":true' + current + "}")
            return (True, '{"ok":false,"error":"stale source revision"' + current + decl.evidence + "}")
        if commit and (proposed != next_rev or token != receipt):
            raise Error("preview does not match this patch")
        if commit and (studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active):
            raise Error("exit play or time travel to apply a model patch")
        var built = evaluate_assembly_cached(next, resolution, 40, self.model_part_cache)
        studio.validate_agent_model_update(target, built.model)
        var evidence = ',"field":' + json_quote(field) + ',"after":' + json_quote(changed) + decl.evidence
        if doc.object_get(args, "proof") >= 0:
            if not record_undo:
                raise Error("request image evidence outside a scene batch")
            var proof = doc.text(doc.object_get(args, "proof"))
            if mode != "preview_patch" or (proof != "finish" and proof != "sheet"):
                raise Error("proof accepts finish or sheet on preview_patch")
            var before = self._evaluate_agent_recipe(source, resolution)
            var before_path = self._model_proof(before, proof)
            var after_path = self._model_proof(built, proof)
            evidence += ',"proof":{"before":' + json_quote(before_path) + ',"after":' + json_quote(after_path) + "}"
        var result = '{"ok":true' + identity + ',"base_revision":' + json_quote(revision) + ',"revision":' + json_quote(next_rev) + ',"preview_token":' + json_quote(receipt) + evidence + ',"reused_parts":' + String(built.cache_hits) + ',"total_parts":' + String(len(built.part_names)) + "}"
        if commit and source != next:
            _ = studio.apply_model_source(built.model, next, resolution, path, target, Vec3(), "", record_undo)
        return (False, result^)

    @no_inline
    def _tool_model_source(
        mut self, mode: String, doc: JsonDocument, args: Int,
        mut studio: FlintStudioState, record_undo: Bool,
    ) -> Tuple[Bool, String]:
        var scoped = mode == "read" or mode == "preview_patch" or mode == "apply_patch"
        if not scoped and mode != "inspect" and mode != "apply" and mode != "source":
            return (True, '{"ok":false,"error":"unknown model mode"}')
        var excluded: List[String] = ["ops", "preset", "spawn", "bounds_min", "bounds_max", "bake_weathering", "base_color"]
        for key in excluded:
            if doc.object_get(args, key) >= 0:
                return (True, '{"ok":false,"error":' + json_quote(String(key) + " conflicts with recipe mode") + "}")
        var target = -1
        var old_source = String("")
        var source_path = String("")
        var resolution = 32
        var old_revision = String("")
        if doc.object_get(args, "target_editor_id") >= 0:
            var id = _parse_strict_json_int(doc, doc.object_get(args, "target_editor_id"))
            if id[0] and id[1] > 0:
                var picked = studio.slot_for_editor_id(UInt64(id[1]))
                if studio.is_alive_id(picked) and studio.app.world.has[StudioModelSource](studio.resolve_entity(picked)):
                    target = studio.model_root(picked)
            if target < 0:
                return (True, '{"ok":false,"error":"target_editor_id is not an editable model"}')
            ref saved = studio.app.world.get_ptr[StudioModelSource](studio.resolve_entity(target)).value()[]
            old_source = saved.source.copy()
            source_path = saved.source_path.copy()
            resolution = saved.resolution
            old_revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + old_source))
        if scoped:
            try:
                return self._model_declaration_call(mode, doc, args, studio, target, old_source, source_path, resolution, old_revision, record_undo)
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        if mode == "source":
            if target < 0:
                return (True, '{"ok":false,"error":"source requires target_editor_id"}')
            return (False, '{"ok":true,"recipe":' + json_quote(old_source) + ',"recipe_path":' + json_quote(source_path) + ',"revision":' + json_quote(old_revision)
                    + ',"editor_id":' + String(studio.editor_id_of(target)) + ',"resolution":' + String(resolution) + "}")
        if mode == "apply":
            if studio.pie.mode != PIE_STOPPED or studio.agent_bus.time_travel_active:
                return (True, '{"ok":false,"error":"exit play or time travel to apply a model"}')
            var expected = doc.object_get(args, "expected_revision")
            if target >= 0 and (expected < 0 or doc.text(expected) != old_revision):
                return (True, '{"ok":false,"error":"stale or missing expected_revision","revision":' + json_quote(old_revision) + "}")
            if target < 0 and expected >= 0:
                return (True, '{"ok":false,"error":"expected_revision requires target_editor_id"}')
        var src_n = doc.object_get(args, "recipe")
        var path_n = doc.object_get(args, "recipe_path")
        if src_n >= 0 and path_n >= 0:
            return (True, '{"ok":false,"error":"choose recipe or recipe_path"}')
        if src_n < 0 and path_n < 0 and (mode == "apply" or target < 0):
            return (True, '{"ok":false,"error":"provide recipe or recipe_path"}')
        var source = doc.text(src_n) if src_n >= 0 else old_source.copy()
        if path_n >= 0:
            source_path = doc.text(path_n)
            if source_path.startswith("/") or not source_path.endswith(".flmodel"):
                return (True, '{"ok":false,"error":"expected a project-relative .flmodel path"}')
            var project = studio.project_root if studio.project_root else self.workspace_root
            var file = read_agent_file(project, source_path, 1024 * 1024)
            if file[0] != SAFE_FS_OK:
                return (True, '{"ok":false,"error":' + json_quote(file[2]) + "}")
            try:
                source = String(from_utf8=file[1].copy())
            except:
                return (True, '{"ok":false,"error":"recipe file must contain UTF-8 text"}')
        var res_n = doc.object_get(args, "resolution")
        if res_n >= 0:
            var value = _parse_strict_json_int(doc, res_n)
            if not value[0] or value[1] < 8 or value[1] > 96:
                return (True, '{"ok":false,"error":"resolution must be an integer in 8..96"}')
            resolution = value[1]
        var position = _parse_vec3_arg(doc, doc.object_get(args, "position"), Vec3())
        if not position[0] or (target >= 0 and doc.object_get(args, "position") >= 0):
            return (True, '{"ok":false,"error":"position is a three-vector for a new model"}')
        try:
            var built = self._evaluate_agent_recipe(source, resolution)
            var revision = String(FlintStudioState._hash_str_u64(String(resolution) + "\n" + source_path + "\n" + source))
            if mode == "inspect":
                var base = ',"expected_revision":' + json_quote(old_revision) if target >= 0 else String("")
                return (False, '{"ok":true,"report":' + built.report + ',"revision":' + json_quote(revision) + base + "}")
            var root = studio.apply_model_source(
                built.model, source, resolution, source_path, target, position[1],
                doc.text(doc.object_get(args, "name"), "Model"), record_undo,
            )
            return (False, '{"ok":true,"entity_id":' + String(root) + ',"editor_id":' + String(studio.editor_id_of(root))
                    + ',"revision":' + json_quote(revision) + ',"report":' + built.report + "}")
        except e:
            return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")

    @no_inline
    def _tool_procedural_eval_sdf(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var mode = doc.object_get(args_node, "mode")
        if mode >= 0:
            return self._tool_model_source(doc.text(mode), doc, args_node, studio, record_undo)
        var recipe_n = doc.object_get(args_node, "recipe")
        var default_preset = String("recipe") if recipe_n >= 0 else String("arch")
        var preset = String(doc.text(doc.object_get(args_node, "preset") if args_node >= 0 else -1, default_preset).strip()).lower()
        var name = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "")
        if name.byte_length() == 0:
            name = "Sdf_" + preset
        var res = max(8, min(40, doc.integer(doc.object_get(args_node, "resolution") if args_node >= 0 else -1, 32 if recipe_n >= 0 else 14)))
        var do_weather = doc.boolean(doc.object_get(args_node, "bake_weathering") if args_node >= 0 else -1, True)
        var do_spawn = doc.boolean(doc.object_get(args_node, "spawn") if args_node >= 0 else -1, True)
        var pos_r = _parse_vec3_arg(doc, doc.object_get(args_node, "position") if args_node >= 0 else -1, Vec3(0.0, 0.0, 0.0))
        var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "base_color") if args_node >= 0 else -1, Vec3(0.72, 0.68, 0.62))
        var bmin_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_min") if args_node >= 0 else -1, Vec3(-1.2, -1.2, -1.2))
        var bmax_r = _parse_vec3_arg(doc, doc.object_get(args_node, "bounds_max") if args_node >= 0 else -1, Vec3(1.2, 1.2, 1.2))
        if not (pos_r[0] and col_r[0] and bmin_r[0] and bmax_r[0]):
            return (True, '{"ok":false,"error":"invalid vector arguments for procedural.eval_sdf"}')

        var g = SdfGraph()
        var ops_n = doc.object_get(args_node, "ops") if args_node >= 0 else -1
        var cur_root = -1
        var bounds_min = bmin_r[1]
        var bounds_max = bmax_r[1]
        if recipe_n >= 0:
            if ops_n >= 0 or doc.object_get(args_node, "preset") >= 0:
                return (True, '{"ok":false,"error":"supply one of recipe, ops or preset"}')
            try:
                var recipe = parse_model_recipe(doc.text(recipe_n))
                var config = recipe.config(res)
                if doc.object_get(args_node, "bounds_min") < 0:
                    bounds_min = config.bounds_min
                if doc.object_get(args_node, "bounds_max") < 0:
                    bounds_max = config.bounds_max
                g = recipe.graph.copy()
            except e:
                return (True, '{"ok":false,"error":' + json_quote(String(e)) + "}")
        elif ops_n >= 0 and doc.nodes[ops_n].kind == 4 and doc.array_size(ops_n) > 0:
            for oi in range(min(32, doc.array_size(ops_n))):
                var on = doc.at(ops_n, oi)
                if on < 0 or doc.nodes[on].kind != 5:
                    continue
                var kind = String(doc.text(doc.object_get(on, "shape"), "sphere").strip()).lower()
                var op_k = String(doc.text(doc.object_get(on, "op"), "union").strip()).lower()
                var op_pos = _parse_vec3_arg(doc, doc.object_get(on, "pos"), Vec3(0.0, 0.0, 0.0))[1]
                var op_sz = _parse_vec3_arg(doc, doc.object_get(on, "size"), Vec3(0.5, 0.5, 0.5))[1]
                var rad = Float32(doc.number(doc.object_get(on, "radius"), 0.5))
                var sm = Float32(doc.number(doc.object_get(on, "smoothness"), 0.12))
                var nid: Int
                if kind == "box":
                    nid = g.box(op_sz, op_pos)
                elif kind == "round_box":
                    nid = g.round_box(op_sz, Float32(0.06), op_pos)
                elif kind == "cylinder":
                    nid = g.cylinder(rad, max(Float32(0.1), op_sz.y), op_pos)
                elif kind == "torus":
                    nid = g.torus(rad, max(Float32(0.05), rad * Float32(0.3)), op_pos)
                elif kind == "capsule":
                    nid = g.capsule(op_pos - Vec3(0.0, op_sz.y, 0.0), op_pos + Vec3(0.0, op_sz.y, 0.0), rad)
                else:
                    nid = g.sphere(rad, op_pos)
                if cur_root < 0:
                    cur_root = nid
                elif op_k == "subtract":
                    cur_root = g.subtract(cur_root, nid)
                elif op_k == "smooth_subtract":
                    cur_root = g.smooth_subtract(cur_root, nid, sm)
                elif op_k == "intersect":
                    cur_root = g.intersect(cur_root, nid)
                elif op_k == "smooth_union":
                    cur_root = g.smooth_union(cur_root, nid, sm)
                else:
                    cur_root = g.union(cur_root, nid)
            if cur_root >= 0:
                g.set_root(cur_root)
        else:
            if preset == "boulder":
                var s0 = g.sphere(Float32(0.65), Vec3(0.0, 0.0, 0.0))
                var s1 = g.sphere(Float32(0.45), Vec3(0.35, -0.1, 0.2))
                g.set_root(g.smooth_union(s0, s1, Float32(0.22)))
            elif preset == "lantern":
                var body = g.round_box(Vec3(0.42, 0.55, 0.42), Float32(0.06), Vec3(0.0, 0.0, 0.0))
                var core = g.sphere(Float32(0.38), Vec3(0.0, 0.0, 0.0))
                g.set_root(g.smooth_subtract(body, core, Float32(0.06)))
            elif preset == "crystal":
                var c0 = g.cone(Float32(0.42), Float32(1.1), Vec3(0.0, -0.5, 0.0))
                var c1 = g.sphere(Float32(0.45), Vec3(0.0, -0.35, 0.0))
                g.set_root(g.smooth_union(c0, c1, Float32(0.10)))
            else:
                var base = g.round_box(Vec3(0.68, 0.72, 0.36), Float32(0.08), Vec3(0.0, 0.0, 0.0))
                var hole = g.cylinder(Float32(0.34), Float32(0.9), Vec3(0.0, -0.15, 0.0))
                var hole_r = g.rotate(hole, Quat.from_axis_angle(Vec3(1.0, 0.0, 0.0), Float32(1.5707963)))
                g.set_root(g.smooth_subtract(base, hole_r, Float32(0.10)))

        var mesh = contour_sdf(g, SdfDcConfig.default(resolution=res, bounds_min=bounds_min, bounds_max=bounds_max))
        var v_cnt = mesh.vertex_count()
        var t_cnt = mesh.triangle_count()
        if v_cnt == 0 or t_cnt == 0:
            return (True, '{"ok":false,"error":"contour_sdf produced an empty mesh; check bounds/ops"}')

        var weathered = False
        if do_weather:
            var w_an = bake_weathering_masks(mesh, WeatheringConfig.default())
            weathered = len(w_an.edge_wear) == v_cnt

        var mesh_id = 0
        var mat_id = 0
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt:
            ref ren = rend_opt.value()[unsafe_offset=0]
            mat_id = ren.register_material(MaterialAsset(base_color=col_r[1], roughness=0.72, metallic=0.04))
            mesh_id = ren.register_mesh(mesh, mat_id, build_lods=False)

        var spawned_eid = -1
        var spawned_ed_id = UInt64(0)
        if do_spawn:
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = not record_undo
            spawned_eid = studio.spawn_entity(
                name=name,
                position=pos_r[1],
                collider_half_extents=(bounds_max - bounds_min) * Float32(0.35),
                base_color=col_r[1],
                roughness=Float32(0.72),
                metallic=Float32(0.04),
                mesh_id=mesh_id,
                record_undo=record_undo,
            )
            studio._suppress_undo_record = prev_sup
            if spawned_eid >= 0:
                spawned_ed_id = studio.editor_id_of(spawned_eid)
            studio.invalidate_capture_cache()

        return (
            False,
            '{"ok":true,"name":' + json_quote(name)
            + ',"preset":' + json_quote(preset)
            + ',"node_count":' + String(g.node_count())
            + ',"vertex_count":' + String(v_cnt)
            + ',"triangle_count":' + String(t_cnt)
            + ',"weathered":' + ("true" if weathered else "false")
            + ',"mesh_id":' + String(mesh_id)
            + ',"entity_id":' + String(spawned_eid)
            + ',"editor_id":' + String(spawned_ed_id)
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_procedural_biome_scatter(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var seed = max(1, doc.integer(doc.object_get(args_node, "seed") if args_node >= 0 else -1, 42))
        var patch_sz = Float32(doc.number(doc.object_get(args_node, "patch_size") if args_node >= 0 else -1, 12.0))
        if not isfinite(patch_sz) or patch_sz < Float32(1.0):
            patch_sz = Float32(12.0)
        var do_spawn = doc.boolean(doc.object_get(args_node, "spawn_entities") if args_node >= 0 else -1, True)
        var spawn_cap = max(1, min(64, doc.integer(doc.object_get(args_node, "spawn_cap") if args_node >= 0 else -1, 24)))

        var surf_eid = _resolve_entity_ref(studio, doc, args_node, "surface_entity_id", "surface_editor_id")
        var surf_mesh = NativeMesh()
        var got_mesh = False
        if surf_eid >= 0 and studio.is_alive_id(surf_eid):
            var mid = studio.entities[surf_eid].mesh_id
            var rend_opt = studio.app.resources.get_ptr[ScalableRenderer]()
            if rend_opt and mid >= 0 and mid < len(rend_opt.value()[unsafe_offset=0].cpu_meshes):
                surf_mesh = rend_opt.value()[unsafe_offset=0].cpu_meshes[mid].copy()
                got_mesh = surf_mesh.triangle_count() > 0
        if not got_mesh:
            var mb = MeshBuilder()
            var half = patch_sz * Float32(0.5)
            mb.add_beveled_box(Vec3(0.0, -0.1, 0.0), Vec3(half, 0.1, half), bevel=Float32(0.0))
            surf_mesh = mb^.finish()

        var bg = BiomeScatterGraph(seed=seed)
        var layers_n = doc.object_get(args_node, "layers") if args_node >= 0 else -1
        if layers_n >= 0 and doc.nodes[layers_n].kind == 4 and doc.array_size(layers_n) > 0:
            for li in range(min(8, doc.array_size(layers_n))):
                var ln = doc.at(layers_n, li)
                if ln < 0 or doc.nodes[ln].kind != 5:
                    continue
                var lname = doc.text(doc.object_get(ln, "name"), "layer_" + String(li))
                var sp_id = doc.integer(doc.object_get(ln, "species_id"), li + 1)
                var spc = Float32(doc.number(doc.object_get(ln, "min_spacing"), 1.5))
                var smin = Float32(doc.number(doc.object_get(ln, "scale_min"), 0.5))
                var smax = Float32(doc.number(doc.object_get(ln, "scale_max"), 1.1))
                var max_i = max(1, min(512, doc.integer(doc.object_get(ln, "max_instances"), 32)))
                var sl_max = Float32(doc.number(doc.object_get(ln, "max_slope_deg"), 45.0))
                var rule = BiomeLayerRule.make(lname, sp_id, target_count=max_i, exclusion_radius=max(Float32(0.25), spc))
                rule.min_slope_deg = Float32(0.0)
                rule.max_slope_deg = sl_max
                rule.scale_min = max(Float32(0.1), smin)
                rule.scale_max = max(Float32(0.1), smax)
                _ = bg.add_layer(rule^)
        else:
            var rule = BiomeLayerRule.make("rocks", 1, target_count=24, exclusion_radius=Float32(1.6))
            rule.min_slope_deg = Float32(0.0)
            rule.max_slope_deg = Float32(45.0)
            rule.scale_min = Float32(0.4)
            rule.scale_max = Float32(0.9)
            _ = bg.add_layer(rule^)

        var ex_n = doc.object_get(args_node, "exclusions") if args_node >= 0 else -1
        if ex_n >= 0 and doc.nodes[ex_n].kind == 4:
            for ei in range(min(16, doc.array_size(ex_n))):
                var en = doc.at(ex_n, ei)
                if en < 0 or doc.nodes[en].kind != 5:
                    continue
                var ek = String(doc.text(doc.object_get(en, "kind"), "disc_xz").strip()).lower()
                if ek == "aabb":
                    var mn = _parse_vec3_arg(doc, doc.object_get(en, "min"), Vec3(-1.0, -1.0, -1.0))[1]
                    var mx = _parse_vec3_arg(doc, doc.object_get(en, "max"), Vec3(1.0, 1.0, 1.0))[1]
                    bg.add_exclusion(BiomeExclusionZone.aabb(mn, mx))
                elif ek == "corridor_xz":
                    var st = _parse_vec3_arg(doc, doc.object_get(en, "start"), Vec3(-2.0, 0.0, 0.0))[1]
                    var ed = _parse_vec3_arg(doc, doc.object_get(en, "end"), Vec3(2.0, 0.0, 0.0))[1]
                    var hw = Float32(doc.number(doc.object_get(en, "half_width"), 1.0))
                    bg.add_exclusion(BiomeExclusionZone.corridor_xz(st, ed, hw))
                else:
                    var ctr = _parse_vec3_arg(doc, doc.object_get(en, "center"), Vec3(0.0, 0.0, 0.0))[1]
                    var rad = Float32(doc.number(doc.object_get(en, "radius"), 1.5))
                    bg.add_exclusion(BiomeExclusionZone.disc_xz(ctr, rad))

        var res = bg.evaluate(surf_mesh)
        var spawned_eids = List[Int]()
        if do_spawn and res.total_count() > 0:
            var n_spawn = min(spawn_cap, res.total_count())
            var before_blob = studio._capture_world_blob() if record_undo else List[UInt8]()
            var prev_ids = studio.selected_entity_ids.copy()
            var prev_primary = studio.selected_entity_id
            var prev_anchor = studio.selection_anchor_id
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = True
            for ii in range(n_spawn):
                ref inst = res.instances[ii]
                var eid = studio.spawn_entity(
                    name="Biome_" + String(inst.species_id) + "_" + String(ii + 1),
                    position=inst.pos + Vec3(0.0, inst.scale.y * Float32(0.35), 0.0),
                    rotation=inst.rot,
                    scale=inst.scale,
                    collider_half_extents=Vec3(0.35, 0.35, 0.35),
                    base_color=Vec3(0.45, 0.56, 0.36),
                    roughness=Float32(0.80),
                    metallic=Float32(0.0),
                    mesh_id=1,
                    record_undo=False,
                )
                if eid >= 0:
                    spawned_eids.append(eid)
            studio._suppress_undo_record = prev_sup
            studio._sync_ecs_and_physics()
            studio.invalidate_capture_cache()
            if record_undo and len(spawned_eids) > 0:
                studio._record_world_tx(
                    TX_BATCH_EDIT,
                    spawned_eids[0],
                    spawned_eids.copy(),
                    before_blob^,
                    prev_ids,
                    prev_primary,
                    prev_anchor,
                    "Biome Scatter (" + String(len(spawned_eids)) + " props)",
                )

        var eids_json = String("[")
        for i in range(len(spawned_eids)):
            if i > 0:
                eids_json += ","
            eids_json += String(spawned_eids[i])
        eids_json += "]"

        return (
            False,
            '{"ok":true,"seed":' + String(seed)
            + ',"layer_count":' + String(bg.layer_count())
            + ',"total_instances":' + String(res.total_count())
            + ',"spawned_count":' + String(len(spawned_eids))
            + ',"entity_ids":' + eids_json
            + ',"undo_depth":' + String(len(studio.undo_stack))
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_studio_fit_material_from_image(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        record_undo: Bool = True,
    ) -> Tuple[Bool, String]:
        var raw_img = doc.text(doc.object_get(args_node, "image_path") if args_node >= 0 else -1, "")
        var mname = doc.text(doc.object_get(args_node, "name") if args_node >= 0 else -1, "fitted_pbr")
        var steps = max(4, min(80, doc.integer(doc.object_get(args_node, "steps") if args_node >= 0 else -1, 16)))
        var starts = max(1, min(16, doc.integer(doc.object_get(args_node, "num_starts") if args_node >= 0 else -1, 8)))
        var use_gpu = doc.boolean(doc.object_get(args_node, "use_gpu") if args_node >= 0 else -1, True)
        var reg_tweaks = doc.boolean(doc.object_get(args_node, "register_tweaks") if args_node >= 0 else -1, True)
        var col_r = _parse_vec3_arg(doc, doc.object_get(args_node, "target_color") if args_node >= 0 else -1, Vec3(0.62, 0.44, 0.32))
        if not col_r[0]:
            return (True, '{"ok":false,"error":"invalid target_color"}')

        var fit_w = 64 if use_gpu else 16
        var fit_h = 64 if use_gpu else 16
        var target_rgb = List[Float32](capacity=fit_w * fit_h * 3)
        var source_kind = String("swatch")
        if raw_img.byte_length() > 0:
            var img_abs: String
            try:
                img_abs = sanitize_output_path(self.workspace_root, raw_img)
            except e:
                return (True, '{"ok":false,"error":' + json_quote("sandbox rejected image_path: " + String(e)) + "}")
            var img_bytes = read_bytes(img_abs)
            var dec = decode_png(img_bytes, 4096)
            if not dec.valid or dec.width <= 0 or dec.height <= 0:
                return (True, '{"ok":false,"error":"failed to decode PNG image_path"}')
            source_kind = String("png")
            for py in range(fit_h):
                var sy = min(dec.height - 1, (py * dec.height) // fit_h)
                for px in range(fit_w):
                    var sx = min(dec.width - 1, (px * dec.width) // fit_w)
                    var argb = dec.pixels[sy * dec.width + sx]
                    var r = Float32((argb >> 16) & 0xFF) / Float32(255.0)
                    var g = Float32((argb >> 8) & 0xFF) / Float32(255.0)
                    var b = Float32(argb & 0xFF) / Float32(255.0)
                    target_rgb.append(r * r)
                    target_rgb.append(g * g)
                    target_rgb.append(b * b)
        else:
            for py in range(fit_h):
                for px in range(fit_w):
                    var wave = Float32(0.92) + Float32(0.08) * sin(Float32(px + py) * Float32(0.5))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].x * wave)))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].y * wave)))
                    target_rgb.append(max(Float32(0.0), min(Float32(1.0), col_r[1].z * wave)))

        var cfg = MaterialFitConfig(num_starts=starts, steps=steps, use_gpu=use_gpu)
        var fit = fit_material_from_rgb(target_rgb, fit_w, fit_h, cfg, mname)
        var rjson = fit.recipe.to_json()
        var ma = fit.recipe.to_material_asset()
        var baked = fit.recipe.bake_to_canvas(64, 64)
        var baked_mat_id = -1
        var albedo_slot = -1
        var normal_slot = -1
        var orm_slot = -1
        var rend_fit = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_fit:
            ref rf = rend_fit.value()[unsafe_offset=0]
            albedo_slot = rf.upload_procedural_texture(baked.albedo.pixels, baked.albedo.width, baked.albedo.height, 0, srgb=True, generate_mips=True)
            if albedo_slot >= 0:
                ma.set_albedo_slot(albedo_slot)
            normal_slot = rf.upload_procedural_texture(baked.normal.pixels, baked.normal.width, baked.normal.height, 1, srgb=False, generate_mips=True)
            if normal_slot >= 0:
                ma.set_normal_slot(normal_slot)
            orm_slot = rf.upload_procedural_texture(baked.orm.pixels, baked.orm.width, baked.orm.height, 2, srgb=False, generate_mips=True)
            if orm_slot >= 0:
                ma.set_orm_slot(orm_slot)
            baked_mat_id = rf.register_material(ma)

        var tweak_ids = List[Int]()
        if reg_tweaks:
            tweak_ids = fit.recipe.register_tweaks(studio.pie_tweaks, prefix=mname)

        self._ensure_memory_store(studio)
        var mem_mat = studio.app.resources.get_ptr_mut[AgentMemoryStore]()
        if mem_mat:
            mem_mat.value()[unsafe_offset=0].save_material_recipe(mname, rjson, raw_img, "diff_material,fitted")

        var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        var assigned = False
        if eid >= 0 and studio.is_alive_id(eid):
            var cur = studio.entities[eid].copy()
            cur.base_color = ma.base_color
            cur.roughness = ma.roughness
            cur.metallic = ma.metallic
            cur.clearcoat = ma.clearcoat
            if baked_mat_id >= 0:
                cur.material_id = baked_mat_id
            var prev_sup = studio._suppress_undo_record
            studio._suppress_undo_record = not record_undo
            assigned = studio.commit_node_edit(eid, cur^, "Fit Material " + mname)
            studio._suppress_undo_record = prev_sup
            studio.invalidate_capture_cache()

        return (
            False,
            '{"ok":true,"name":' + json_quote(mname)
            + ',"source":' + json_quote(source_kind)
            + ',"fit_resolution":' + String(fit_w)
            + ',"requested_gpu":' + ("true" if use_gpu else "false")
            + ',"initial_loss":' + _fmt_json_f64(Float64(fit.initial_loss))
            + ',"final_loss":' + _fmt_json_f64(Float64(fit.final_loss))
            + ',"used_gpu":' + ("true" if fit.used_gpu else "false")
            + ',"material_id":' + String(baked_mat_id)
            + ',"albedo_slot":' + String(albedo_slot)
            + ',"normal_slot":' + String(normal_slot)
            + ',"orm_slot":' + String(orm_slot)
            + ',"textures_baked":true'
            + ',"recipe_bytes":' + String(rjson.byte_length())
            + ',"recipe":' + rjson
            + ',"tweaks_registered":' + String(len(tweak_ids))
            + ',"entity_id":' + String(eid)
            + ',"assigned":' + ("true" if assigned else "false")
            + ',"state_hash":' + json_quote(String(studio.state_hash())) + "}",
        )

    @no_inline
    def _tool_studio_preview_neural_transition(
        mut self,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
    ) -> Tuple[Bool, String]:
        var dur_r = _parse_finite_f32_arg(doc, doc.object_get(args_node, "duration_sec") if args_node >= 0 else -1, Float32(0.6))
        var duration_sec = max(Float32(0.1), min(Float32(5.0), dur_r[1] if dur_r[0] else Float32(0.6)))
        var num_frames = max(4, min(120, doc.integer(doc.object_get(args_node, "num_frames") if args_node >= 0 else -1, 18)))
        var attach = doc.boolean(doc.object_get(args_node, "attach_component") if args_node >= 0 else -1, True)
        var head_x = Float32(1.0)
        var head_z = Float32(0.0)
        if args_node >= 0:
            var hn = doc.object_get(args_node, "heading")
            if hn >= 0 and doc.nodes[hn].kind == 4 and doc.array_size(hn) >= 2:
                head_x = Float32(doc.number(doc.at(hn, 0), 1.0))
                head_z = Float32(doc.number(doc.at(hn, 1), 0.0))

        var comp = NeuralInbetweenComponent()
        var n_joints = 8
        for f in range(NEURAL_CONTEXT_FRAMES):
            var pose = List[MbXform](capacity=n_joints)
            for j in range(n_joints):
                var px = Float32(f) * Float32(0.04) * head_x if j == 0 else Float32(0.0)
                var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
                var pz = Float32(f) * Float32(0.04) * head_z if j == 0 else Float32(0.0)
                pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
            comp.push_context_pose(pose)

        var tgt_poses = List[List[MbXform]]()
        var goal_pose = List[MbXform](capacity=n_joints)
        for j in range(n_joints):
            var px = Float32(1.0) * head_x if j == 0 else Float32(0.0)
            var py = Float32(0.92) if j == 0 else Float32(0.15) * Float32(j)
            var pz = Float32(1.0) * head_z if j == 0 else Float32(0.0)
            goal_pose.append(MbXform(MbVec3(px, py, pz), MbQuat.identity()))
        tgt_poses.append(goal_pose^)
        var req_id = comp.enqueue_target(tgt_poses^, desired_heading_x=head_x, desired_heading_z=head_z, priority=2)

        # Pump REAL `MotionBricksWorker` (ONNX if loaded, else procedural foot-locked inbetweening — NEVER a sine-bob fake!)
        if not studio.app.resources.has[MotionBricksBridgeResource]():
            studio.app.insert_resource(
                MotionBricksBridgeResource(MotionBricksWorker.procedural(make_default_soma_skeleton()))
            )
        var mb_opt = studio.app.resources.get_ptr_mut[MotionBricksBridgeResource]()
        var pumped = False
        if mb_opt:
            pumped = mb_opt.value()[unsafe_offset=0].worker.pump_sync(comp)
        if not pumped:
            var fallback_w = MotionBricksWorker.procedural(make_default_soma_skeleton())
            pumped = fallback_w.pump_sync(comp)
        var swapped = comp.swap_buffers_if_ready(force=True)
        var actual_frames = comp.front_clip.num_frames()
        var from_model = comp.front_clip.from_neural_model
        var samp = comp.sample_current(Float32(1.0) / NEURAL_SAMPLE_RATE)
        var stance = comp.foot_stance_mask(samp.contacts)
        var rem_sec = comp.remaining_seconds()

        var eid = _resolve_entity_ref(studio, doc, args_node, "entity_id", "editor_id")
        var attached = False
        if attach and eid >= 0 and studio.is_alive_id(eid):
            var ent = studio.resolve_entity(eid)
            if ent.valid() and studio.app.world.is_alive(ent):
                _ = studio.app.world.register_component[NeuralInbetweenComponent]()
                _ = studio.app.world.insert[NeuralInbetweenComponent](ent, comp^)
                attached = True

        var st_json = String("[")
        for si in range(len(stance)):
            if si > 0:
                st_json += ","
            st_json += "true" if stance[si] else "false"
        st_json += "]"

        return (
            False,
            '{"ok":true,"request_id":' + String(req_id)
            + ',"clip_frames":' + String(actual_frames)
            + ',"requested_frames":' + String(num_frames)
            + ',"duration_sec":' + _fmt_json_f64(Float64(duration_sec))
            + ',"pumped":' + ("true" if pumped else "false")
            + ',"swapped":' + ("true" if swapped else "false")
            + ',"from_neural_model":' + ("true" if from_model else "false")
            + ',"used_neural":' + ("true" if samp.used_neural else "false")
            + ',"remaining_sec":' + _fmt_json_f64(Float64(rem_sec))
            + ',"foot_stance_mask":' + st_json
            + ',"entity_id":' + String(eid)
            + ',"component_attached":' + ("true" if attached else "false") + "}",
        )




    def _ensure_memory_store(self, mut studio: FlintStudioState):
        _ensure_memory_store(self.workspace_root, studio)

    def _dispatch_studio2_tool(
        mut self,
        tool_name: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> Tuple[Bool, String]:
        var needs_sync_auth = False
        var res = dispatch_mcp_studio2_tool(
            tool_name,
            doc,
            args_node,
            self.workspace_root,
            self.client_name,
            studio,
            has_renderer,
            ren_ptr,
            needs_sync_auth,
        )
        if needs_sync_auth:
            var synced_auth = self.sync_director_auth_sessions(studio)
            return (res[0], res[1].replace("__FLINT_SYNC_AUTH__", String(synced_auth)))
        return res

    def _handle_request_bytes(
        mut self,
        raw: List[UInt8],
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        self.requests_handled += 1
        self._active_signed_envelope = String("")
        var doc: JsonDocument
        if self.hmac_auth_enabled and not self._gate_bypass:
            var raw_str = String(unsafe_from_utf8=raw)
            var auth_res = verify_mcp_envelope(self.session_auth, raw_str)
            if not auth_res.ok:
                self.hmac_rejected_count += 1
                self.last_auth_error = auth_res.error_code
                return _jsonrpc_err(
                    "null",
                    MCP_ERR_UNAUTHORIZED,
                    "Unauthorized: MCP HMAC envelope verification failed ("
                    + auth_res.error_code
                    + ")",
                )
            self.hmac_verified_count += 1
            self.last_verified_seq = auth_res.seq
            self.last_auth_error = String("")
            self.session_authenticated = True
            self._active_signed_envelope = raw_str
            var payload_bytes = List[UInt8](capacity=auth_res.payload.byte_length())
            for pb in auth_res.payload.as_bytes():
                payload_bytes.append(pb)
            doc = parse_json(payload_bytes)
        else:
            doc = parse_json(raw)
        if doc.valid and doc.root >= 0 and doc.nodes[doc.root].kind == 4:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: JSON-RPC batches are not supported; send one object per message")
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            return _jsonrpc_err("null", JSONRPC_PARSE_ERROR, "Parse error: invalid JSON object")

        var jv = doc.text(doc.object_get(doc.root, "jsonrpc"), "")
        var method_node = doc.object_get(doc.root, "method")
        var id_node = doc.object_get(doc.root, "id")
        var has_id = id_node >= 0
        var id_raw = _json_raw_id(doc, id_node)

        if jv != "2.0" or method_node < 0 or doc.nodes[method_node].kind != 3:
            return _jsonrpc_err(id_raw, JSONRPC_INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")

        var method = doc.text(method_node)

        # Enforce optional `auth_token` on `initialize` and all requests!
        if self.auth_token.byte_length() > 0:
            var supplied_tok = Self._extract_auth_token(doc)
            if method == "initialize":
                if not _const_time_str_eq(supplied_tok, self.auth_token):
                    if not has_id:
                        return String()
                    return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: invalid or missing auth_token")
                self.session_authenticated = True
            else:
                if not self.session_authenticated:
                    if supplied_tok.byte_length() > 0 and _const_time_str_eq(supplied_tok, self.auth_token):
                        self.session_authenticated = True
                    else:
                        if not has_id:
                            return String()
                        return _jsonrpc_err(id_raw, MCP_ERR_UNAUTHORIZED, "Unauthorized: session not authenticated")

        # Lifecycle: socket clients (and the stdio loop) must `initialize` before anything but `ping`.
        if (
            (self.active_client_key != 0 or self.require_initialize)
            and not self.initialized
            and method != "initialize"
            and method != "ping"
        ):
            if not has_id:
                return String()
            return _jsonrpc_err(id_raw, MCP_ERR_NOT_INITIALIZED, "Server not initialized: send initialize first")

        # Notifications (`id` omitted) produce no response frame per JSON-RPC 2.0 / MCP spec
        if not has_id:
            if method == "notifications/initialized":
                self.initialized = True
            return String()

        if method == "initialize":
            self.initialized = True
            var params_node = doc.object_get(doc.root, "params")
            var want_ver = String("")
            if params_node >= 0:
                var ci = doc.object_get(params_node, "clientInfo")
                if ci >= 0:
                    self.client_name = doc.text(doc.object_get(ci, "name"), "mcp-client")
                var pv = doc.object_get(params_node, "protocolVersion")
                if pv >= 0 and doc.nodes[pv].kind == 3:
                    want_ver = doc.text(pv)
            self.protocol_version = negotiate_mcp_protocol_version(want_ver)
            # The tool/resource/prompt catalogs are live-backed; listChanged notifications are unused.
            var init_res = (
                '{"protocolVersion":' + json_quote(self.protocol_version)
                + ',"capabilities":{"tools":{"listChanged":false},"resources":{"subscribe":false,"listChanged":false},"prompts":{"listChanged":false}}'
                + ',"serverInfo":{"name":"flint-engine-mcp-v2","version":"5.0.0","build":'
                + json_quote(build_stamp()) + "}}"
            )
            return _jsonrpc_ok(id_raw, init_res)

        if method == "ping":
            return _jsonrpc_ok(id_raw, "{}")

        if method == "tools/list":
            return _jsonrpc_ok(
                id_raw,
                _studio2_augment_tools_list_json(_mcp_tools_list_json(self._structured()), self._structured()),
            )

        if method == "resources/list":
            return _jsonrpc_ok(id_raw, _studio2_augment_resources_list_json(_mcp_resources_list_json()))

        if method == "resources/read":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "resources/read requires params object")
            var uri = doc.text(doc.object_get(params_node, "uri"), "")
            if uri.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "resources/read requires uri string")
            return self._handle_resources_read(id_raw, uri, studio, assets)

        if method == "prompts/list":
            return _jsonrpc_ok(id_raw, _mcp_prompts_list_json())

        if method == "prompts/get":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "prompts/get requires params object")
            var pname = doc.text(doc.object_get(params_node, "name"), "")
            if pname.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "prompts/get requires prompt name")
            var pargs = doc.object_get(params_node, "arguments")
            return self._handle_prompts_get(id_raw, pname, doc, pargs, studio)

        if method == "tools/call":
            var params_node = doc.object_get(doc.root, "params")
            if params_node < 0 or doc.nodes[params_node].kind != 5:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call requires params object")
            var tname = doc.text(doc.object_get(params_node, "name"), "")
            if tname.byte_length() == 0:
                return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "tools/call missing tool name")
            var args_node = doc.object_get(params_node, "arguments")
            var args_str = json_text(doc, args_node) if args_node >= 0 else String("{}")
            # Stable identity: `editor_id` (never reused) resolves to the current slot and wins over a
            # legacy integer `entity_id`, which may point at a different entity after a slot is reused.
            var ed_node = doc.object_get(args_node, "editor_id") if args_node >= 0 else -1
            if ed_node >= 0:
                var ed_parsed = _parse_strict_json_int(doc, ed_node)
                if not ed_parsed[0] or ed_parsed[1] <= 0:
                    return _jsonrpc_ok(id_raw, _mcp_tool_result('{"ok":false,"error":"editor_id must be a positive integer"}', is_error=True, structured=self._structured()))
                var slot = studio.slot_for_editor_id(UInt64(ed_parsed[1]))
                if slot < 0:
                    return _jsonrpc_ok(
                        id_raw,
                        _mcp_tool_result(
                            '{"ok":false,"error":"unknown editor_id","editor_id":' + String(ed_parsed[1]) + "}",
                            is_error=True,
                            structured=self._structured(),
                        ),
                    )
                var inner = args_str
                var ib = inner.as_bytes()
                var body = String("")
                if len(ib) >= 2:
                    body = String(unsafe_from_utf8=ib[1 : len(ib) - 1])
                var sep = "," if body.strip().byte_length() > 0 else ""
                # Keys are looked up first-match, so the resolved slot goes in front of any old `entity_id`.
                var new_args = '{"entity_id":' + String(slot) + sep + body + "}"
                var new_req = (
                    '{"jsonrpc":"2.0","id":0,"method":"tools/call","params":{"name":'
                    + json_quote(tname) + ',"arguments":' + new_args + "}}"
                )
                var nb = List[UInt8](capacity=new_req.byte_length())
                for b in new_req.as_bytes():
                    nb.append(b)
                var ndoc = parse_json(nb)
                if not ndoc.valid:
                    return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "could not rewrite arguments for editor_id")
                var np = ndoc.object_get(ndoc.root, "params")
                var na = ndoc.object_get(np, "arguments")
                return self._finish_tool_call(id_raw, tname, new_args, ndoc, na, studio, assets, pool, has_renderer, ren_ptr)
            return self._finish_tool_call(id_raw, tname, args_str, doc, args_node, studio, assets, pool, has_renderer, ren_ptr)

        return _jsonrpc_err(id_raw, JSONRPC_METHOD_NOT_FOUND, "Method not found: " + method)

    def _handle_resources_read(
        self,
        id_raw: String,
        uri: String,
        studio: FlintStudioState,
        assets: AssetServer,
    ) -> String:
        """Serves live `flint://scene/digest`, `flint://project/schema`, and `flint://docs/art_recipes`."""
        if uri == "flint://scene/digest":
            var bnd = _scene_world_bounds(studio, -1)
            var live_cnt = 0
            var vis_cnt = 0
            var light_cnt = 0
            var ents_brief = String("[")
            for i in range(len(studio.entities)):
                ref e = studio.entities[i]
                if not e.alive:
                    continue
                live_cnt += 1
                if e.visible and e.enabled:
                    vis_cnt += 1
                var eh = studio.resolve_entity(i)
                if eh.valid() and (
                    studio.app.world.has[PointLightComponent](eh)
                    or studio.app.world.has[SpotLightComponent](eh)
                ):
                    light_cnt += 1
                if live_cnt <= 32:
                    if live_cnt > 1:
                        ents_brief += ","
                    ents_brief += (
                        '{"editor_id":' + String(studio.editor_id_of(i))
                        + ',"entity_id":' + String(i)
                        + ',"name":' + json_quote(e.name)
                        + ',"position":' + _fmt_vec3_json(e.translation) + "}"
                    )
            ents_brief += "]"
            var nav_opt = studio.app.resources.get_ptr[NavPluginStateResource]()
            var nav_polys = nav_opt.value()[unsafe_offset=0].navmesh.poly_count() if nav_opt else 0
            var digest = (
                '{"live_entities":' + String(live_cnt)
                + ',"visible_entities":' + String(vis_cnt)
                + ',"light_count":' + String(light_cnt)
                + ',"mood":' + json_quote(studio.art_env.mood_name)
                + ',"exposure":' + _fmt_json_f64(Float64(studio.art_env.exposure))
                + ',"fog_density":' + _fmt_json_f64(Float64(studio.art_env.fog_density))
                + ',"camera":{"eye":' + _fmt_vec3_json(studio.cam_pos)
                + ',"target":' + _fmt_vec3_json(studio.cam_target)
                + ',"fov_deg":' + _fmt_json_f64(Float64(studio.fov_y_deg)) + "}"
                + ',"bounds_min":' + _fmt_vec3_json(bnd[0])
                + ',"bounds_max":' + _fmt_vec3_json(bnd[1])
                + ',"navmesh_polys":' + String(nav_polys)
                + ',"state_hash":' + json_quote(String(studio.state_hash()))
                + ',"entities":' + ents_brief + "}"
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"application/json","text":' + json_quote(digest) + "}]}",
            )

        if uri == "flint://project/schema":
            var comps_json = String("[")
            var sorted_idx = studio.registry.sorted_entry_indices()
            for si in range(len(sorted_idx)):
                ref entry = studio.registry.entries[sorted_idx[si]]
                if si > 0:
                    comps_json += ","
                comps_json += (
                    '{"name":' + json_quote(entry.schema_name)
                    + ',"is_pod":' + ("true" if entry.is_pod else "false")
                    + ',"version":' + String(entry.schema_version) + "}"
                )
            comps_json += "]"

            var acts_json = String("[")
            for ai in range(len(studio.input_map.actions)):
                if ai > 0:
                    acts_json += ","
                acts_json += json_quote(studio.input_map.actions[ai].name)
            acts_json += "]"

            var ctxs_json = String("[")
            for ci in range(len(studio.input_map.contexts)):
                if ci > 0:
                    ctxs_json += ","
                ctxs_json += json_quote(studio.input_map.contexts[ci].name)
            ctxs_json += "]"

            var tweaks_json = String("[")
            var seen_tw = List[String]()
            var tw_cnt = 0
            var res_tp = studio.app.resources.get_ptr[TweakPanel]()
            if res_tp:
                _append_tweaks_from_panel(res_tp.value()[unsafe_offset=0], "world_resource", "", seen_tw, tweaks_json, tw_cnt)
            _append_tweaks_from_panel(studio.pie_tweaks, "studio_pie", "", seen_tw, tweaks_json, tw_cnt)
            tweaks_json += "]"

            var schema_json = (
                '{"components":' + comps_json
                + ',"input_actions":' + acts_json
                + ',"input_contexts":' + ctxs_json
                + ',"tweaks":' + tweaks_json
                + ',"mounted_archives":' + String(len(assets.mounts))
                + ',"live_meshes":' + String(assets.meshes.live_count)
                + ',"live_textures":' + String(assets.textures.live_count) + "}"
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"application/json","text":' + json_quote(schema_json) + "}]}",
            )

        if uri == "flint://docs/art_recipes" or uri.startswith("flint://docs/art_recipes#"):
            var section_q = String("")
            var hash_pos = uri.find("#")
            if hash_pos >= 0 and hash_pos + 1 < uri.byte_length():
                section_q = String(uri[byte = hash_pos + 1 : uri.byte_length()])
            var doc_bytes = read_bytes(self.workspace_root + "/docs/FLINT_ART_RECIPES.md")
            if len(doc_bytes) == 0:
                var launcher = _resolve_flint_launcher_path()
                if launcher.byte_length() > 0:
                    var eng_root = parent_directory(parent_directory(launcher))
                    doc_bytes = read_bytes(eng_root + "/docs/FLINT_ART_RECIPES.md")
            if len(doc_bytes) == 0:
                doc_bytes = read_bytes("docs/FLINT_ART_RECIPES.md")
            var body = (
                _extract_markdown_section(String(unsafe_from_utf8=doc_bytes), section_q)
                if len(doc_bytes) > 0
                else String("# Flint Art Recipes\nUse scene.set_mood, procedural.create_mesh, material.create_procedural, light.spawn, scene.solve_layout, and render.capture_multiview.\n")
            )
            return _jsonrpc_ok(
                id_raw,
                '{"contents":[{"uri":' + json_quote(uri) + ',"mimeType":"text/markdown","text":' + json_quote(body) + "}]}",
            )

        if uri.startswith("flint://memory/"):
            var mem_opt = studio.app.resources.get_ptr[AgentMemoryStore]()
            var found = False
            var mime = String("application/json")
            var body = String("")
            if mem_opt:
                var r = mem_opt.value()[unsafe_offset=0].render_resource(uri)
                found = r[0]
                mime = r[1]
                body = r[2]
            else:
                var tmp_mem = AgentMemoryStore(self.workspace_root)
                _ = tmp_mem.load_from_disk(self.workspace_root)
                var r = tmp_mem.render_resource(uri)
                found = r[0]
                mime = r[1]
                body = r[2]
            if found:
                return _jsonrpc_ok(
                    id_raw,
                    '{"contents":[{"uri":'
                    + json_quote(uri)
                    + ',"mimeType":'
                    + json_quote(mime)
                    + ',"text":'
                    + json_quote(body)
                    + "}]}",
                )

        return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "Unknown MCP resource URI: " + uri)

    def _handle_prompts_get(
        self,
        id_raw: String,
        pname: String,
        doc: JsonDocument,
        args_node: Int,
        studio: FlintStudioState,
    ) -> String:
        """Hydrates live task prompt templates (`compose-scene`, `lookdev-audit`, `debug-gameplay`, `web-export`)."""
        var live_cnt = studio.live_entity_count()
        var mood_cur = studio.art_env.mood_name if studio.art_env.mood_name.byte_length() > 0 else String("default")
        var desc: String
        var text: String

        if pname == "compose-scene":
            var theme = doc.text(doc.object_get(args_node, "theme") if args_node >= 0 else -1, "architectural courtyard")
            var style = doc.text(doc.object_get(args_node, "style") if args_node >= 0 else -1, mood_cur)
            desc = "Compose and ground a 3D scene with declarative layout solving and multiview critique"
            text = (
                "Compose a 3D scene for theme '" + theme + "' in style '" + style + "' "
                + "(current live entities: " + String(live_cnt) + "). "
                + "1) Read flint://scene/digest and flint://docs/art_recipes. "
                + "2) Spawn procedural meshes, materials, and lights atomically via scene.batch_apply. "
                + "3) Ground and arrange props declaratively with scene.solve_layout (preview dry_run:true, then commit with settle_ticks). "
                + "4) Run scene.inspect_semantic until floating_count==0 and penetration_count==0, then verify with render.capture_multiview."
            )
        elif pname == "lookdev-audit":
            var focus = doc.text(doc.object_get(args_node, "focus_entity") if args_node >= 0 else -1, "scene")
            var mood = doc.text(doc.object_get(args_node, "mood") if args_node >= 0 else -1, mood_cur)
            desc = "Closed-loop lookdev exposure, framing, material, and FLIP diff audit"
            text = (
                "Perform a lookdev audit focused on '" + focus + "' (mood: '" + mood + "', live entities: " + String(live_cnt) + "). "
                + "1) Capture a 4-angle turnaround via render.capture_multiview (preset='turntable_4', annotate_som=true, inline_image=true). "
                + "2) Inspect luminance p05/p50/p95, clipped_white_ratio, crushed_black_ratio, and hero_thirds_offset telemetry. "
                + "3) Tune lighting/atmosphere/materials and F6 tweaks (tweaks.list / tweaks.set). "
                + "4) Re-capture with reference_path to verify FLIP improvement."
            )
        elif pname == "debug-gameplay":
            var symptom = doc.text(doc.object_get(args_node, "symptom") if args_node >= 0 else -1, "verify gameplay invariants")
            var target = doc.text(doc.object_get(args_node, "target_entity") if args_node >= 0 else -1, "Player")
            desc = "100x-realtime autonomous PIE playtest and invariant debugging"
            text = (
                "Debug gameplay issue '" + symptom + "' for target '" + target + "' (live entities: " + String(live_cnt) + "). "
                + "1) Inspect flint://project/schema and ecs.inspect_components on the target entity. "
                + "2) Run pie.run_playtest with invariants (no_fall_below_y, no_nan_state, max_penetration_m, trigger_reached, stagnation_stuck_ticks) to capture a deterministic .flrp repro. "
                + "3) Check code.diagnostics, fix gameplay code if authorized via code.build_hot_reload, and re-run pie.run_playtest to prove 0 violations."
            )
        elif pname == "web-export":
            var title = doc.text(doc.object_get(args_node, "title") if args_node >= 0 else -1, "Flint Showcase")
            var profile = doc.text(doc.object_get(args_node, "profile") if args_node >= 0 else -1, "web")
            desc = "Verify scene readiness for zero-npm single-file WebGL2+WASM publishing"
            text = (
                "Prepare '" + title + "' for profile '" + profile + "' (live entities: " + String(live_cnt) + "). "
                + "1) Audit grounding and frustum framing with scene.inspect_semantic and render.capture_multiview. "
                + "2) Check tweaks.list and flint://project/schema for portable controls. "
                + "3) Save the scene via scene.save and run the single-file WebGL2+WASM export pipeline."
            )
        else:
            return _jsonrpc_err(id_raw, JSONRPC_INVALID_PARAMS, "Unknown MCP prompt: " + pname)

        var res = (
            '{"description":' + json_quote(desc)
            + ',"messages":[{"role":"user","content":{"type":"text","text":' + json_quote(text) + "}}]}"
        )
        return _jsonrpc_ok(id_raw, res)

    def _finish_tool_call(
        mut self,
        id_raw: String,
        tname: String,
        args_str: String,
        doc: JsonDocument,
        args_node: Int,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        has_renderer: Bool,
        ren_ptr: Int,
    ) -> String:
        var mutating = (
            mcp_tool_is_mutating(tname)
            or _studio2_tool_is_mutating(tname)
            or (
                (
                    tname == "render.capture_viewport"
                    or tname == "render.capture_multiview"
                    or tname == "render.capture_turntable_gif"
                )
                and _capture_writes_outside_scratch(self.workspace_root, doc, args_node)
            )
        )
        if tname == "procedural.eval_sdf" and args_node >= 0:
            var mode = doc.text(doc.object_get(args_node, "mode"))
            if mode == "inspect" or mode == "source" or mode == "read" or mode == "preview_patch":
                mutating = False
        if tname == "asset.revise_motion":
            var mode = doc.text(doc.object_get(args_node, "mode"))
            mutating = mode != "read" and mode != "preview_patch"
        if tname == "scene.solve_layout" and args_node >= 0 and doc.boolean(doc.object_get(args_node, "dry_run"), False):
            mutating = False
        var ev_seq = self.next_event_seq
        self.next_event_seq += 1

        # The agent retrying a call the user approved (Studio already ran it): hand back that result.
        if not self._gate_bypass:
            var replayed = self._take_replayed_result(Self.call_fingerprint(self.active_client_key, tname, args_str))
            if replayed[0]:
                return _jsonrpc_ok(id_raw, _mcp_tool_result(replayed[1], is_error=False, structured=self._structured()))

        # HARD Director DAG role allowlist, session authorization & stage turn-budget enforcement
        var dir_opt = studio.app.resources.get_ptr_mut[DirectorGraph]()
        if dir_opt:
            ref dgraph = dir_opt.value()[unsafe_offset=0]
            var arg_mode = doc.text(doc.object_get(args_node, "mode")) if args_node >= 0 else String("")
            var arg_kind = doc.text(doc.object_get(args_node, "kind")) if args_node >= 0 else String("")
            var arg_field = doc.text(doc.object_get(args_node, "field")) if args_node >= 0 else String("")
            var bound_sid = self.director_session_id
            var active_sid = self.director_stage_id if self.director_stage_id >= 0 else dgraph.active_running_stage()
            var has_dir_check = False
            var allow_chk = (True, String("allowed"))
            if bound_sid.byte_length() > 0 and dgraph.find_session_index(bound_sid) >= 0:
                has_dir_check = True
                allow_chk = dgraph.authorize_session_tool(
                    bound_sid, tname, self._active_signed_envelope, arg_mode, arg_kind, arg_field
                )
            elif active_sid >= 0:
                has_dir_check = True
                var stage_sess = String("")
                for dni in range(len(dgraph.nodes)):
                    if dgraph.nodes[dni].stage_id == active_sid:
                        stage_sess = dgraph.nodes[dni].session_id
                        break
                if stage_sess.byte_length() > 0 and dgraph.find_session_index(stage_sess) >= 0:
                    allow_chk = dgraph.authorize_session_tool(
                        stage_sess, tname, self._active_signed_envelope, arg_mode, arg_kind, arg_field
                    )
                else:
                    allow_chk = dgraph.check_tool_allowed(active_sid, tname, arg_mode, arg_kind, arg_field)
            if has_dir_check and not allow_chk[0]:
                var forbid_json = (
                    '{"ok":false,"forbidden_by_director":true,"stage_id":'
                    + String(active_sid)
                    + ',"tool":'
                    + json_quote(tname)
                    + ',"error":'
                    + json_quote(allow_chk[1])
                    + "}"
                )
                var fev = McpToolEvent(
                    seq=ev_seq,
                    tool_name=tname,
                    params_json=args_str,
                    result_json=forbid_json,
                    elapsed_ms=0.0,
                    ok=False,
                    is_mutating=mutating,
                    blocked_by_gate=True,
                )
                self._record_tool_event(fev^)
                return _jsonrpc_err(id_raw, MCP_ERR_FORBIDDEN, allow_chk[1])

        # `code.build_status` only finishes a build the gate already let through.
        var gate_ok = tname == "code.build_status" or self._consume_gate_allowance(tname, mutating, args_str)
        if not gate_ok:
            var blocked_json = (
                '{"ok":false,"approval_required":true,"gate_seq":'
                + String(ev_seq)
                + ',"tool":'
                + json_quote(tname)
                + ',"message":"Tool call requires user approval in Studio Agent Mission Control"}'
            )
            var bev = McpToolEvent(
                seq=ev_seq,
                tool_name=tname,
                params_json=args_str,
                result_json=blocked_json,
                elapsed_ms=0.0,
                ok=False,
                is_mutating=mutating,
                blocked_by_gate=True,
            )
            bev.affected_entities = _extract_affected_entities(doc, args_node, "")
            self._record_tool_event(bev^)
            return _jsonrpc_ok(id_raw, _mcp_tool_result(blocked_json, is_error=True, structured=self._structured()))

        var t0 = get_time()
        self._last_inline_images_b64.clear()
        self._last_inline_images_mime.clear()
        # Undo entries made by this call are tagged with the calling agent (Phase 6 origin): socket
        # clients map to their own agent session, the in-process / stdio client to -1 ("external").
        var prev_origin = studio._active_tx_agent_id
        studio._active_tx_agent_id = (
            Int(studio.agent_for_mcp_client(self.active_client_key, self.client_name)) if self.active_client_key != 0 else -1
        )
        var outcome = self._dispatch_tool_call(
            tname, doc, args_node, studio, assets, pool, has_renderer, ren_ptr
        )
        studio._active_tx_agent_id = prev_origin
        self._last_outcome_json = outcome[1]
        self._last_outcome_failed = outcome[0]
        var elapsed_ms = max(0.0, (get_time() - t0) * 1000.0)
        var ev = McpToolEvent(
            seq=ev_seq,
            tool_name=tname,
            params_json=args_str,
            result_json=outcome[1],
            elapsed_ms=elapsed_ms,
            ok=not outcome[0],
            is_mutating=mutating,
            blocked_by_gate=False,
        )
        ev.replay_step_id = self._replay_step_id
        ev.affected_entities = _extract_affected_entities(doc, args_node, outcome[1])
        self._record_tool_event(ev^)
        var res_json = _mcp_tool_result_with_images(
            outcome[1],
            is_error=outcome[0],
            structured=self._structured(),
            inline_images_b64=self._last_inline_images_b64,
            inline_images_mime=self._last_inline_images_mime,
        )
        self._last_inline_images_b64.clear()
        self._last_inline_images_mime.clear()
        return _jsonrpc_ok(id_raw, res_json)

    def handle_jsonrpc(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, False, 0)

    def handle_jsonrpc_with_renderer(
        mut self,
        req_json: String,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
        mut ren: FlintAaaVulkanRenderer,
    ) -> String:
        var raw = List[UInt8](capacity=req_json.byte_length())
        for b in req_json.as_bytes():
            raw.append(b)
        return self._handle_request_bytes(raw, studio, assets, pool, True, Int(Pointer(to=ren)))

    def serve_stdio_loop(
        mut self,
        mut studio: FlintStudioState,
        mut assets: AssetServer,
        mut pool: JobPool,
    ) -> Int:
        """Runs a blocking MCP `stdio` server reading bounded `Content-Length` or newline JSON-RPC from `stdin` (fd 0).
        Like socket clients, the stdio client must `initialize` first: anything but `ping` before it gets
        `MCP_ERR_NOT_INITIALIZED` (-32002)."""
        self.require_initialize = True
        var stream_buf = List[UInt8]()
        var scratch = List[UInt8](length=8192, fill=0)
        var answered = 0
        var rx_off = 0
        var rx_hint = 0
        while True:
            var space = (MAX_MCP_MESSAGE_BYTES + 1) - (len(stream_buf) - rx_off)
            var ask = min(8192, max(1, space))
            var n = Int(external_call["read", Int64](Int32(0), scratch.unsafe_ptr(), Int64(ask)))
            if n < 0:
                if last_errno() == _EINTR:
                    continue
                break
            if n == 0:
                break
            for i in range(n):
                stream_buf.append(scratch[i])

            var fatal_err = False
            while True:
                var frame = parse_mcp_frame_at(stream_buf, rx_off, rx_hint)
                if frame.protocol_error:
                    var err_resp = _jsonrpc_err("null", frame.error_code, frame.error_message)
                    var err_bytes = encode_mcp_frame(err_resp, use_content_length=frame.used_content_length)
                    _ = send_span_bounded(1, Span(err_bytes), timeout_ms=2000, is_socket=False)
                    if frame.recoverable:
                        continue
                    fatal_err = True
                    break
                if not frame.has_frame:
                    break
                var resp = self._handle_request_bytes(frame.payload, studio, assets, pool, False, 0)
                if resp.byte_length() > 0:
                    var out_bytes = encode_mcp_frame(resp, use_content_length=frame.used_content_length)
                    if not send_span_bounded(1, Span(out_bytes), timeout_ms=2000, is_socket=False):
                        fatal_err = True
                        break
                    answered += 1
            rx_hint -= rx_off
            _compact_rx(stream_buf, rx_off)
            rx_off = 0
            if rx_hint < 0:
                rx_hint = 0
            if fatal_err:
                break
        return answered


comptime MCP_ERR_FORBIDDEN: Int = -32003


