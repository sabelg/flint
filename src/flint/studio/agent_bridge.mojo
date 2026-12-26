"""Flint Studio Unified Agent Runtime Bridge (`agent_bridge.mojo`).

Pure-Mojo 1.2 runtime orchestrator connecting:
  - `AcpClient` (`flint.devtools.acp_client`) — coding-agent JSON-RPC 2.0 streams
  - `McpToolEvent` (`flint.devtools.mcp_transport`, re-exported as `BridgedMcpEvent` compat alias)
  - `JobRunner` (`flint.devtools.job_runner`) — non-blocking build/test background jobs
  - `AgentTelemetryBus` (`flint.studio.agent_bus`) — unified timeline, approvals, trails, time-travel
  - `CodeDrawer` (`flint.studio.code_drawer`) — inline Mojo diffs & compiler diagnostics
  - `ToastManager` (`flint.studio.notifications`) — non-blocking Studio notifications

Also provides:
  - `seed_demo_agent_showcase(...)`: deterministic showcase fixture for gallery shots
    (`03_agent_theatre.png`, `04_code_scene_split.png`) and instant inspection
  - `start_scripted_demo(...)` + `tick_scripted_demo(...)`: deterministic fixed-dt live
    multi-step playback for interactive "Watch Demo Agent" sessions
"""
from std.collections import List
from std.math import isfinite, max
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Quat, Vec3
from flint.devtools.acp_client import (
    ACP_FAILED,
    ACP_READY,
    ACP_ERR_INVALID_PARAMS,
    ACP_ERR_NOT_FOUND,
    ACP_ERR_REFUSED,
    AE_CMD_APPROVAL,
    AE_DONE,
    AE_ERROR,
    AE_FILE_PROPOSAL,
    AE_MESSAGE,
    AE_PERMISSION,
    AE_PLAN,
    AE_READY,
    AE_SERVICE,
    AE_THOUGHT,
    AE_TOOL,
    AE_TOOL_UPDATE,
    AcpClient,
    AcpEvent,
)
from flint.devtools.job_runner import (
    JOB_FAILED,
    JOB_KIND_BUILD_SO,
    JOB_SUCCEEDED,
    JobRunner,
)
from flint.devtools.mcp_auth import McpSessionAuth
from flint.devtools.mcp_transport import McpToolEvent
from flint.devtools.problems import (
    DIAG_INFO,
    DIAG_SRC_AGENT,
    DIAG_SRC_BUILD,
    DIAG_WARNING,
    Diagnostic,
)
from flint.assets.json_write import json_quote
from flint.devtools.safe_fs import (
    SAFE_FS_MISSING,
    SAFE_FS_OK,
    ConfinedPath,
    read_agent_file,
    read_confined_regular,
    resolve_confined_path,
    text_hash64,
    write_confined_durable,
)
from flint.studio.agent_bus import (
    ACT_BUILD_HOTRELOAD,
    ACT_ENTITY_DESPAWN,
    ACT_ENTITY_SPAWN,
    ACT_ENTITY_TRANSFORM,
    ACT_MATERIAL_STYLE,
    AGENT_STATUS_IDLE,
    APPROVAL_EDITS,
    APPROVAL_SRC_ACP_PERM,
    APPROVAL_SRC_ACP_RUN,
    APPROVAL_SRC_ACP_WRITE,
    APPROVAL_SRC_MCP_TOOL,
    APPROVAL_STEP,
    GHOST_DESPAWN,
    GHOST_MATERIAL,
    GHOST_NONE,
    GHOST_SPAWN,
    GHOST_TRANSFORM,
    ROLE_GAMEPLAY_CODER,
    ROLE_SCENE_BUILDER,
    STEP_REJECTED,
    AgentGhostPreview,
    AgentTelemetryBus,
    PendingApproval,
    action_kind_from_mcp_tool,
    agent_role_accent_rgba8,
)
from flint.studio.code_drawer import (
    BUILD_STATUS_BUILDING,
    BUILD_STATUS_ERROR,
    BUILD_STATUS_OK,
    CODE_MODE_DIFF_UNIFIED,
    CodeDrawer,
)
from flint.studio.agent_critic import (
    AgentCritic,
    CriticMetrics,
    CriticVerdict,
)
from flint.studio.agent_director import (
    ARTIFACT_SCENE_DIGEST,
    DirectorArtifact,
    DirectorGraph,
    close_hmac_secret_fd,
)
from flint.studio.agent_launch import (
    AGENT_SOURCE_NONE,
    AGENT_SOURCE_TOML,
    AgentChoice,
    is_project_agent_trusted,
    session_preamble,
    trust_project_agent_command,
)
from flint.studio.notifications import (
    TOAST_AGENT,
    TOAST_ERROR,
    TOAST_SUCCESS,
    TOAST_WARN,
    ToastManager,
)


# ============================================================================
# 1. Unified MCP Event Alias & JSON Spatial Extractors
# ============================================================================

comptime BridgedMcpEvent = McpToolEvent
"""Compatibility alias for `McpToolEvent` (which now lives below `flint.studio` in `flint.devtools.mcp_transport`)."""


def _str_to_bytes(s: String) -> List[UInt8]:
    var out = List[UInt8](capacity=s.byte_length())
    for b in s.as_bytes():
        out.append(b)
    return out^


def _parse_json_str(s: String) -> JsonDocument:
    if s.byte_length() == 0:
        return JsonDocument()
    return parse_json(_str_to_bytes(s))


def _extract_vec3_from_obj(doc: JsonDocument, obj_node: Int, key: String) -> Tuple[Bool, Vec3]:
    if not doc.valid or obj_node < 0 or doc.nodes[obj_node].kind != 5:
        return (False, Vec3())
    var arr = doc.object_get(obj_node, key)
    if arr < 0 or doc.nodes[arr].kind != 4 or doc.array_size(arr) < 3:
        return (False, Vec3())
    var c0 = doc.at(arr, 0)
    var c1 = doc.at(arr, 1)
    var c2 = doc.at(arr, 2)
    if doc.nodes[c0].kind != 2 or doc.nodes[c1].kind != 2 or doc.nodes[c2].kind != 2:
        return (False, Vec3())
    var x = Float32(doc.nodes[c0].number)
    var y = Float32(doc.nodes[c1].number)
    var z = Float32(doc.nodes[c2].number)
    if not (isfinite(x) and isfinite(y) and isfinite(z)):
        return (False, Vec3())
    return (True, Vec3(x, y, z))


def _first_option_of_kind(kinds: List[String], ids: List[String], want: String) -> String:
    var n = min(len(kinds), len(ids))
    for i in range(n):
        if kinds[i] == want:
            return ids[i]
    return String()


def _extract_path_from_location(loc: String) -> String:
    var colon = loc.rfind(":").or_else(-1)
    if colon > 0:
        return String(loc[byte=0:colon])
    return loc


def _ghost_kind_for_mcp_tool(tool_name: String) -> UInt8:
    if (
        tool_name == "procedural.create_mesh"
        or tool_name == "procedural.eval_sdf"
        or tool_name == "procedural.biome_scatter"
    ):
        return GHOST_SPAWN
    if tool_name == "scene.solve_layout":
        return GHOST_TRANSFORM
    if tool_name == "shader.compile_and_hotswap" or tool_name == "studio.fit_material_from_image":
        return GHOST_MATERIAL
    var act = action_kind_from_mcp_tool(tool_name)
    if act == ACT_ENTITY_SPAWN:
        return GHOST_SPAWN
    if act == ACT_ENTITY_TRANSFORM:
        return GHOST_TRANSFORM
    if act == ACT_ENTITY_DESPAWN:
        return GHOST_DESPAWN
    if act == ACT_MATERIAL_STYLE:
        return GHOST_MATERIAL
    if tool_name == "ecs.patch_components":
        return GHOST_TRANSFORM
    return GHOST_NONE


def _summarize_mcp_event(ev: McpToolEvent, pdoc: JsonDocument, rdoc: JsonDocument) -> String:
    var name = pdoc.text(pdoc.object_get(pdoc.root, "name"), "") if pdoc.valid else String("")
    var eid = ev.affected_entities[0] if len(ev.affected_entities) > 0 else (
        rdoc.integer(rdoc.object_get(rdoc.root, "entity_id"), -1) if rdoc.valid else -1
    )
    if ev.tool_name == "ecs.spawn_entity":
        return "Spawn " + (name if name.byte_length() > 0 else ("#" + String(eid)))
    if ev.tool_name == "prefab.spawn":
        var p = pdoc.text(pdoc.object_get(pdoc.root, "prefab_path"), "prefab") if pdoc.valid else String("prefab")
        return "Spawn prefab " + p
    if ev.tool_name == "entity.set_transform":
        return "Transform #" + String(eid)
    if ev.tool_name == "ecs.patch_components":
        return "Patch " + (name if name.byte_length() > 0 else ("#" + String(eid)))
    if ev.tool_name == "ecs.despawn_entity":
        return "Despawn #" + String(eid)
    if ev.tool_name == "material.assign" or ev.tool_name == "render.configure_npr_cel":
        return "Style #" + String(eid)
    if ev.tool_name == "render.capture_viewport":
        var out_p = pdoc.text(pdoc.object_get(pdoc.root, "output_path"), "viewport.png") if pdoc.valid else String("viewport.png")
        return "Capture " + out_p
    if ev.tool_name == "studio.pie_control":
        var a = pdoc.text(pdoc.object_get(pdoc.root, "action"), "play") if pdoc.valid else String("play")
        return "PIE: " + a
    if ev.tool_name == "nav.bake" or ev.tool_name == "nav.query_path":
        return "NavMesh " + ev.tool_name
    if ev.tool_name == "code.build_hot_reload":
        return "Build & Hot-Reload gameplay"
    if ev.tool_name == "procedural.generate_asset":
        var pre = pdoc.text(pdoc.object_get(pdoc.root, "preset"), "asset") if pdoc.valid else String("asset")
        return "Forge " + pre
    if ev.tool_name == "scene.set_mood":
        var m = pdoc.text(pdoc.object_get(pdoc.root, "mood"), "") if pdoc.valid else String("")
        if m.byte_length() == 0 and pdoc.valid:
            m = pdoc.text(pdoc.object_get(pdoc.root, "preset"), "mood")
        return "Mood: " + (m if m.byte_length() > 0 else String("preset"))
    if ev.tool_name == "render.set_atmosphere":
        return "Atmosphere"
    if ev.tool_name == "procedural.create_mesh":
        var sh = pdoc.text(pdoc.object_get(pdoc.root, "shape"), "") if pdoc.valid else String("")
        if sh.byte_length() == 0 and pdoc.valid:
            sh = pdoc.text(pdoc.object_get(pdoc.root, "primitive"), "mesh")
        return "Mesh " + (sh if sh.byte_length() > 0 else String("mesh"))
    if ev.tool_name == "material.create_procedural":
        var mn = name if name.byte_length() > 0 else (
            pdoc.text(pdoc.object_get(pdoc.root, "preset"), "") if pdoc.valid else String("")
        )
        if mn.byte_length() == 0 and pdoc.valid:
            mn = pdoc.text(pdoc.object_get(pdoc.root, "pattern"), "material")
        return "Material " + (mn if mn.byte_length() > 0 else String("material"))
    if ev.tool_name == "light.spawn":
        var lk = pdoc.text(pdoc.object_get(pdoc.root, "kind"), "") if pdoc.valid else String("")
        if lk.byte_length() == 0 and pdoc.valid:
            lk = pdoc.text(pdoc.object_get(pdoc.root, "type"), "point")
        return "Light " + (lk if lk.byte_length() > 0 else String("point"))
    if ev.tool_name == "camera.set_view":
        return "Camera View"
    if ev.tool_name == "scene.batch_apply":
        var ops_n = -1
        if pdoc.valid:
            var on = pdoc.object_get(pdoc.root, "ops")
            if on < 0:
                on = pdoc.object_get(pdoc.root, "operations")
            if on >= 0 and pdoc.nodes[on].kind == 4:
                ops_n = pdoc.array_size(on)
        return "Batch Apply (" + String(max(0, ops_n)) + " ops)" if ops_n >= 0 else String("Batch Apply")
    # Bet A Closed-Loop AI tools
    if ev.tool_name == "render.capture_multiview":
        var pr = pdoc.text(pdoc.object_get(pdoc.root, "preset"), "turntable_4") if pdoc.valid else String("turntable_4")
        return "Multiview (" + pr + ")"
    if ev.tool_name == "scene.inspect_semantic":
        return "Semantic Audit"
    if ev.tool_name == "ecs.inspect_components":
        return "Inspect Components #" + String(eid) if eid >= 0 else String("Inspect Components")
    if ev.tool_name == "scene.solve_layout":
        var dry = pdoc.boolean(pdoc.object_get(pdoc.root, "dry_run"), False) if pdoc.valid else False
        return "Preview Layout" if dry else "Solve Layout"
    if ev.tool_name == "tweaks.list":
        return "List Tweaks"
    if ev.tool_name == "tweaks.set":
        var tn = pdoc.text(pdoc.object_get(pdoc.root, "name"), "tweak") if pdoc.valid else String("tweak")
        return "Tweak " + tn
    if ev.tool_name == "pie.inject_input":
        var act = pdoc.text(pdoc.object_get(pdoc.root, "action"), "input") if pdoc.valid else String("input")
        return "PIE Input: " + act
    if ev.tool_name == "pie.run_playtest":
        var md = pdoc.text(pdoc.object_get(pdoc.root, "mode"), "scripted") if pdoc.valid else String("scripted")
        return "Playtest (" + md + ")"
    # Bet B/C/D Supertools
    if ev.tool_name == "shader.compile_and_hotswap":
        var sp = pdoc.text(pdoc.object_get(pdoc.root, "preset"), "shader") if pdoc.valid else String("shader")
        return "Hot-Swap Shader: " + sp
    if ev.tool_name == "render.set_stylized_post":
        var lp = pdoc.text(pdoc.object_get(pdoc.root, "preset"), "") if pdoc.valid else String("")
        if lp.byte_length() == 0 and pdoc.valid:
            lp = pdoc.text(pdoc.object_get(pdoc.root, "lut_preset"), "post")
        return "Stylized Post: " + (lp if lp.byte_length() > 0 else String("custom"))
    if ev.tool_name == "render.capture_turntable_gif":
        var op = pdoc.text(pdoc.object_get(pdoc.root, "output_path"), "turntable.gif") if pdoc.valid else String("turntable.gif")
        return "Turntable GIF " + op
    if ev.tool_name == "studio.publish_web":
        var tgt = pdoc.text(pdoc.object_get(pdoc.root, "target"), "web") if pdoc.valid else String("web")
        return "Publish " + tgt
    if ev.tool_name == "procedural.eval_sdf":
        var sn = name if name.byte_length() > 0 else (
            pdoc.text(pdoc.object_get(pdoc.root, "preset"), "sdf") if pdoc.valid else String("sdf")
        )
        return "SDF Sculpt: " + (sn if sn.byte_length() > 0 else String("mesh"))
    if ev.tool_name == "procedural.biome_scatter":
        return "Biome Scatter"
    if ev.tool_name == "studio.fit_material_from_image":
        var mn = name if name.byte_length() > 0 else String("photo")
        return "Fit PBR: " + mn
    if ev.tool_name == "studio.preview_neural_transition":
        return "Neural Transition"
    return ev.tool_name


# ============================================================================
# 2. Deterministic Showcase Diff Content & Scripted Demo State
# ============================================================================

def _demo_controller_old_source() -> String:
    return (
        "from flint.core.math import Vec3\n"
        "\n"
        "struct HeroMotionState(Copyable, Movable):\n"
        "    var velocity: Vec3\n"
        "    var coyote_timer: Float32\n"
        "    var dash_cooldown: Float32\n"
        "    var grounded: Bool\n"
        "\n"
        "    def __init__(out self):\n"
        "        self.velocity = Vec3()\n"
        "        self.coyote_timer = Float32(0.0)\n"
        "        self.dash_cooldown = Float32(0.0)\n"
        "        self.grounded = True\n"
        "\n"
        "def step_hero_motion(mut st: HeroMotionState, move_x: Float32, jump_pressed: Bool, dt: Float32):\n"
        "    if st.grounded:\n"
        "        st.coyote_timer = Float32(0.06)\n"
        "    else:\n"
        "        st.coyote_timer = max(Float32(0.0), st.coyote_timer - dt)\n"
        "    st.velocity.x = move_x * Float32(5.5)\n"
        "    if jump_pressed and st.coyote_timer > Float32(0.0):\n"
        "        st.velocity.y = Float32(7.2)\n"
        "        st.coyote_timer = Float32(0.0)\n"
        "        st.grounded = False\n"
    )


def _demo_controller_new_source() -> String:
    return (
        "from flint.core.math import Vec3\n"
        "\n"
        "comptime HERO_COYOTE_SEC: Float32 = 0.12\n"
        "comptime HERO_RUN_SPEED: Float32 = 6.8\n"
        "comptime HERO_JUMP_IMPULSE: Float32 = 8.4\n"
        "\n"
        "struct HeroMotionState(Copyable, Movable):\n"
        "    var velocity: Vec3\n"
        "    var coyote_timer: Float32\n"
        "    var dash_cooldown: Float32\n"
        "    var grounded: Bool\n"
        "\n"
        "    def __init__(out self):\n"
        "        self.velocity = Vec3()\n"
        "        self.coyote_timer = Float32(0.0)\n"
        "        self.dash_cooldown = Float32(0.0)\n"
        "        self.grounded = True\n"
        "\n"
        "def step_hero_motion(mut st: HeroMotionState, move_x: Float32, jump_pressed: Bool, dt: Float32):\n"
        "    if st.grounded:\n"
        "        st.coyote_timer = HERO_COYOTE_SEC\n"
        "    else:\n"
        "        st.coyote_timer = max(Float32(0.0), st.coyote_timer - dt)\n"
        "    st.dash_cooldown = max(Float32(0.0), st.dash_cooldown - dt)\n"
        "    st.velocity.x = move_x * HERO_RUN_SPEED\n"
        "    if jump_pressed and st.coyote_timer > Float32(0.0):\n"
        "        st.velocity.y = HERO_JUMP_IMPULSE\n"
        "        st.coyote_timer = Float32(0.0)\n"
        "        st.grounded = False\n"
    )


struct ScriptedDemoState(Copyable, Movable):
    """Deterministic multi-step playback controller for interactive Visual Agent Theatre demos."""
    var active: Bool
    var elapsed_sec: Float32
    var stage: Int
    var scene_agent_id: UInt32
    var coder_agent_id: UInt32
    var target_eid: Int
    var target_pos: Vec3
    var prev_pos: Vec3
    var last_approval_id: UInt64
    var spawn_step_id: UInt64
    var move_step_id: UInt64

    def __init__(out self):
        self.active = False
        self.elapsed_sec = Float32(0.0)
        self.stage = 0
        self.scene_agent_id = 0
        self.coder_agent_id = 0
        self.target_eid = 1
        self.target_pos = Vec3(0.0, 1.2, 0.0)
        self.prev_pos = Vec3(-2.4, 0.9, -1.2)
        self.last_approval_id = 0
        self.spawn_step_id = 0
        self.move_step_id = 0


def _slice_lines(text: String, line_1based: Int, limit: Int) -> String:
    """`fs/read_text_file` `line` / `limit` (1-based first line, max line count; <= 0 = no bound)."""
    if line_1based <= 1 and limit <= 0:
        return text
    var b = text.as_bytes()
    var n = len(b)
    var start = 0
    var ln = 1
    var first = max(1, line_1based)
    while ln < first and start < n:
        if b[start] == 10:
            ln += 1
        start += 1
    if limit <= 0:
        return String(text[byte=start:n])
    var end = start
    var taken = 0
    while end < n and taken < limit:
        if b[end] == 10:
            taken += 1
        end += 1
    return String(text[byte=start:end])


def _acp_file_snapshot(root: String, user_path: String) -> Tuple[Bool, String, String, Bool, String]:
    """Resolves an agent file path inside `root` and reads its current text from disk.
    Returns `(ok, rel_path, old_text, existed, error)`."""
    var cp: ConfinedPath
    try:
        cp = resolve_confined_path(root, user_path)
    except e:
        return (False, String(""), String(""), False, "path rejected: " + String(e))
    var rd = read_confined_regular(cp)
    if rd[0] == SAFE_FS_OK:
        return (True, cp.rel(), String(unsafe_from_utf8=rd[1]), True, String(""))
    if rd[0] == SAFE_FS_MISSING:
        return (True, cp.rel(), String(""), False, String(""))
    return (False, cp.rel(), String(""), False, "target is not a readable regular file (symlink, FIFO or too large)")


# ============================================================================
# 3. `StudioAgentRuntime`: Unified ACP + MCP + Jobs + Theatre + CodeDrawer Bridge
# ============================================================================

struct PooledAcpSlot(Movable):
    """Self-contained pooled ACP worker slot for concurrent multi-agent Director stages."""
    var client: AcpClient
    var role: UInt8
    var stage_id: Int
    var session_id: String
    var auth: McpSessionAuth
    var pending_prompt: String
    var pending_role: UInt8
    var secret_fd: Int
    var agent_id: UInt32
    var swallow_done: Int
    var swallowed_prompt_id: Int
    var cancelled_agent_id: UInt32
    var cancelled_turn_id: UInt32
    var briefed_session: String
    var briefed_role: UInt8

    def __init__(
        out self,
        role: UInt8,
        stage_id: Int,
        session_id: String,
        auth: McpSessionAuth,
        agent_id: UInt32 = UInt32(0),
    ):
        self.client = AcpClient()
        self.role = role
        self.stage_id = stage_id
        self.session_id = session_id
        self.auth = auth.copy()
        self.pending_prompt = String()
        self.pending_role = role
        self.secret_fd = -1
        self.agent_id = agent_id
        self.swallow_done = 0
        self.swallowed_prompt_id = -1
        self.cancelled_agent_id = 0
        self.cancelled_turn_id = 0
        self.briefed_session = String()
        self.briefed_role = UInt8(255)

    def cancel_prompt(mut self, bus: AgentTelemetryBus):
        # A queued prompt can take ownership before the old client replies.
        # Keep late permission denials attached to the cancelled turn.
        self.cancelled_agent_id = self.agent_id
        var si = bus.find_session_index(self.agent_id)
        self.cancelled_turn_id = bus.sessions[si].active_turn_id if si >= 0 else UInt32(0)
        self.client.cancel()
        self.swallow_done += 1
        self.swallowed_prompt_id = self.client.prompt_id


struct StudioAgentRuntime(Movable):
    """Coordinates live ACP agents (single-path `acp_pool`), MCP v2 tool events, background builds, and demo playback."""
    var acp_agent_id: UInt32
    var acp_command: String
    var acp_source: Int
    var workspace_root: String
    var mcp_socket_path: String
    var flint_bin_path: String
    var jobs: JobRunner
    var demo: ScriptedDemoState
    var build_generation: Int
    var mcp_events_processed: UInt64
    var acp_events_processed: UInt64
    var _last_mcp_toast_sec: Float64
    var agent_label: String  # who answers, e.g. "Claude Code"; empty when no agent is configured
    var stderr_path: String  # the agent's own log, for when it fails to start
    var pending_untrusted_command: String  # flint.toml [agent] command awaiting explicit user trust
    var pending_untrusted_label: String
    var trust_config_path: String  # optional override for trusted_agents.cfg (empty = default)
    var pending_prompt: String  # typed before the agent was ready; sent once it is
    var pending_role: UInt8
    var briefed_session: String  # the ACP session that already had the Studio preamble
    var briefed_role: UInt8  # the Studio role last briefed in `briefed_session` (255 = unbriefed)
    var active_role: UInt8  # currently selected Studio role
    var role_session_ids: List[String]  # per-role tracked ACP session IDs (5 slots: 0..4)
    var followup_agents: List[UInt32]  # prompts queued while a turn ran, sent in order after it
    var followup_roles: List[UInt8]
    var followup_texts: List[String]
    var swallow_done: Int  # ends of turns that were steered away: their turn is already closed
    var _swallowed_prompt_id: Int  # ACP `prompt_id` already marked for swallowing (-1 = none)
    var memory_digest: String  # cached `<1.5 KB` `.flint/memory/` digest injected into session_preamble
    var active_director_stage: Int  # live DirectorGraph stage dispatched over ACP (-1 = none)
    var last_turn_completed_seq: UInt64  # increments on every non-swallowed AE_DONE
    var last_turn_completed_reason: String
    var pending_critic_agent_ids: List[UInt32]  # FIFO queue of completed ACP agent_ids awaiting post-turn critic (#089)
    var pending_critic_reasons: List[String]
    var auto_critic_pending: Bool  # compat mirror of `len(pending_critic_agent_ids) > 0` (also honors direct test trigger)
    var acp_pool: List[PooledAcpSlot]  # pooled per-stage/per-role ACP sessions for concurrent multi-agent turns
    var active_pool_idx: Int
    var last_auth_session_id: String
    var last_auth_stage_id: Int
    var last_auth_secret: String
    var has_pending_mcp_auth_binding: Bool
    var last_rollback_cancelled_agents: List[UInt32]
    var last_rollback_cancelled_slots: Int

    def __init__(out self):
        self.agent_label = String()
        self.stderr_path = String("/dev/null")
        self.pending_untrusted_command = String()
        self.pending_untrusted_label = String()
        self.trust_config_path = String()
        self.pending_prompt = String()
        self.pending_role = ROLE_SCENE_BUILDER
        self.briefed_session = String()
        self.briefed_role = UInt8(255)
        self.active_role = ROLE_SCENE_BUILDER
        self.role_session_ids = List[String](capacity=5)
        for _ in range(5):
            self.role_session_ids.append(String())
        self.followup_agents = List[UInt32]()
        self.followup_roles = List[UInt8]()
        self.followup_texts = List[String]()
        self.swallow_done = 0
        self._swallowed_prompt_id = -1
        self.memory_digest = String()
        self.active_director_stage = -1
        self.last_turn_completed_seq = UInt64(0)
        self.last_turn_completed_reason = String()
        self.pending_critic_agent_ids = List[UInt32]()
        self.pending_critic_reasons = List[String]()
        self.auto_critic_pending = False
        self.acp_pool = List[PooledAcpSlot]()
        self.active_pool_idx = -1
        self.last_auth_session_id = String("")
        self.last_auth_stage_id = -1
        self.last_auth_secret = String("")
        self.has_pending_mcp_auth_binding = False
        self.last_rollback_cancelled_agents = List[UInt32]()
        self.last_rollback_cancelled_slots = 0
        self.acp_agent_id = 0
        self.acp_command = String()
        self.acp_source = AGENT_SOURCE_NONE
        self.workspace_root = String(".")
        self.mcp_socket_path = String()
        self.flint_bin_path = String("flint-studio")
        self.jobs = JobRunner()
        self.demo = ScriptedDemoState()
        self.build_generation = 0
        self.mcp_events_processed = 0
        self.acp_events_processed = 0
        self._last_mcp_toast_sec = -10.0

    def _ensure_interactive_slot(mut self, role: UInt8 = ROLE_SCENE_BUILDER, agent_id: UInt32 = UInt32(0)) -> Int:
        """Guarantees `self.acp_pool[0]` exists as the single-path interactive ACP slot."""
        if len(self.acp_pool) == 0:
            var slot = PooledAcpSlot(
                role, -1, "interactive-0", McpSessionAuth(UInt64(1)), agent_id if agent_id != UInt32(0) else self.acp_agent_id
            )
            if self.mcp_socket_path.byte_length() > 0:
                slot.client.configure_studio_mcp_socket(self.flint_bin_path, self.mcp_socket_path)
            self.acp_pool.append(slot^)
        else:
            if agent_id != UInt32(0):
                self.acp_pool[0].agent_id = agent_id
            if self.mcp_socket_path.byte_length() > 0 and self.acp_pool[0].client.mcp_servers_json.byte_length() == 0:
                self.acp_pool[0].client.configure_studio_mcp_socket(self.flint_bin_path, self.mcp_socket_path)
        self.active_pool_idx = 0
        return 0

    def primary_acp_active(self) -> Bool:
        """True when interactive `acp_pool[0]` (or any pooled slot) has an active ACP client."""
        return len(self.acp_pool) > 0 and self.acp_pool[0].client.active()

    def primary_acp_busy(self) -> Bool:
        """True when interactive `acp_pool[0]` has an in-flight turn."""
        return len(self.acp_pool) > 0 and self.acp_pool[0].client.busy()

    def primary_acp_pid(self) -> Int:
        """Returns the live OS PID of `acp_pool[0]` (or 0 when inactive)."""
        return Int(self.acp_pool[0].client.proc.pid) if len(self.acp_pool) > 0 else 0

    def configure_studio_mcp_socket_on_pool(mut self, flint_bin_path: String, mcp_socket_path: String):
        """Updates MCP Unix socket configuration for all active and future `acp_pool` slots."""
        if flint_bin_path.byte_length() > 0:
            self.flint_bin_path = flint_bin_path
        self.mcp_socket_path = mcp_socket_path
        if self.mcp_socket_path.byte_length() > 0:
            for i in range(len(self.acp_pool)):
                self.acp_pool[i].client.configure_studio_mcp_socket(self.flint_bin_path, self.mcp_socket_path)

    def configure_acp(
        mut self,
        command: String,
        workspace_root: String,
        mcp_socket_path: String = "",
        flint_bin_path: String = "flint-studio",
    ):
        self.acp_command = command
        self.workspace_root = workspace_root if workspace_root.byte_length() > 0 else String(".")
        self.mcp_socket_path = mcp_socket_path
        self.flint_bin_path = flint_bin_path if flint_bin_path.byte_length() > 0 else String("flint-studio")
        if self.mcp_socket_path.byte_length() > 0:
            for i in range(len(self.acp_pool)):
                self.acp_pool[i].client.configure_studio_mcp_socket(self.flint_bin_path, self.mcp_socket_path)

    def start_acp(
        mut self,
        mut bus: AgentTelemetryBus,
        role: UInt8 = ROLE_GAMEPLAY_CODER,
        now_sec: Float64 = 0.0,
    ) -> Bool:
        if self.acp_command.byte_length() == 0:
            return False
        var idx = self._ensure_interactive_slot(role)
        if self.acp_source == AGENT_SOURCE_TOML and not is_project_agent_trusted(
            self.workspace_root, self.acp_command, self.trust_config_path
        ):
            self.acp_pool[idx].client._fail("untrusted flint.toml [agent] command refused: " + self.acp_command)
            return False
        var aid = self._ensure_role_session(bus, role)
        self.acp_agent_id = aid
        self.acp_pool[idx].agent_id = aid
        self.acp_pool[idx].role = role
        self.swallow_done = 0
        self._swallowed_prompt_id = -1
        self.acp_pool[idx].swallow_done = 0
        self.acp_pool[idx].swallowed_prompt_id = -1
        if self.mcp_socket_path.byte_length() > 0:
            self.acp_pool[idx].client.configure_studio_mcp_socket(self.flint_bin_path, self.mcp_socket_path)
        return self.acp_pool[idx].client.start(self.acp_command, self.workspace_root, self.stderr_path, now_sec)

    def configure_agent(
        mut self,
        choice: AgentChoice,
        workspace_root: String,
        mcp_socket_path: String,
        flint_bin_path: String,
        stderr_path: String = "/dev/null",
    ):
        """Remembers which agent to start (see `flint.studio.agent_launch`); it starts on the first prompt.

        Refuses untrusted `AGENT_SOURCE_TOML` commands until explicitly approved via `trust_project_agent()`."""
        self.stderr_path = stderr_path if stderr_path.byte_length() > 0 else String("/dev/null")
        var eff_root = workspace_root if workspace_root.byte_length() > 0 else String(".")
        if (
            choice.source == AGENT_SOURCE_TOML
            and choice.command.byte_length() > 0
            and not is_project_agent_trusted(eff_root, choice.command, self.trust_config_path)
        ):
            self.agent_label = String()
            self.acp_source = AGENT_SOURCE_NONE
            self.pending_untrusted_command = choice.command
            self.pending_untrusted_label = choice.label
            self.configure_acp(String(), eff_root, mcp_socket_path, flint_bin_path)
            return
        self.agent_label = choice.label
        self.acp_source = choice.source
        self.pending_untrusted_command = choice.untrusted_toml_command
        self.pending_untrusted_label = choice.untrusted_toml_label
        self.configure_acp(choice.command, eff_root, mcp_socket_path, flint_bin_path)

    def has_untrusted_project_agent(self) -> Bool:
        return self.pending_untrusted_command.byte_length() > 0

    def trust_project_agent(mut self) -> Bool:
        """Explicitly approves and persists the workspace's `flint.toml` `[agent] command`, activating it."""
        if self.pending_untrusted_command.byte_length() == 0:
            return False
        if not trust_project_agent_command(
            self.workspace_root, self.pending_untrusted_command, self.trust_config_path
        ):
            return False
        var cmd = self.pending_untrusted_command
        var lbl = self.pending_untrusted_label
        self.pending_untrusted_command = String()
        self.pending_untrusted_label = String()
        if len(self.acp_pool) > 0 and self.acp_pool[0].client.active():
            self.acp_pool[0].client.stop()
        self.agent_label = lbl if lbl.byte_length() > 0 else String("Agent")
        self.acp_source = AGENT_SOURCE_TOML
        var ws = self.workspace_root
        var sock = self.mcp_socket_path
        var bin = self.flint_bin_path
        self.configure_acp(cmd, ws, sock, bin)
        return True

    def dismiss_untrusted_project_agent(mut self):
        """Dismisses the pending untrusted `flint.toml` `[agent] command` without trusting it."""
        self.pending_untrusted_command = String()
        self.pending_untrusted_label = String()

    def agent_configured(self) -> Bool:
        return self.acp_command.byte_length() > 0

    def current_briefed_role(self) -> UInt8:
        return self.briefed_role

    def switch_role(mut self, role: UInt8):
        """Updates active Studio role and marks re-brief required whenever switching between the 4 roles."""
        self.active_role = role
        if self.briefed_role != role:
            self.briefed_session = String()

    def _briefed(mut self, role: UInt8, text: String) -> String:
        """The prompt with Studio's role preamble + `.flint/memory/` digest in front on first prompt or role switch."""
        var idx = self._ensure_interactive_slot(role)
        return self._briefed_pooled(idx, role, text)

    def pool_size(self) -> Int:
        return len(self.acp_pool)

    def acquire_pooled_acp_session(
        mut self,
        role: UInt8,
        stage_id: Int,
        session_id: String,
        auth: McpSessionAuth,
        agent_id: UInt32 = UInt32(0),
    ) -> Int:
        """Acquires or creates a `PooledAcpSlot` cryptographically bound to `(role, stage_id, session_id, auth)`."""
        for i in range(len(self.acp_pool)):
            if self.acp_pool[i].session_id == session_id or (
                self.acp_pool[i].role == role and self.acp_pool[i].stage_id == stage_id
            ):
                self.acp_pool[i].stage_id = stage_id
                self.acp_pool[i].session_id = session_id
                self.acp_pool[i].auth = auth.copy()
                if agent_id != UInt32(0):
                    self.acp_pool[i].agent_id = agent_id
                if self.mcp_socket_path.byte_length() > 0:
                    self.acp_pool[i].client.configure_studio_mcp_socket_auth(
                        self.flint_bin_path, self.mcp_socket_path, auth.clone_peer()
                    )
                self.active_pool_idx = i
                return i
        var slot = PooledAcpSlot(role, stage_id, session_id, auth, agent_id)
        if self.mcp_socket_path.byte_length() > 0:
            slot.client.configure_studio_mcp_socket_auth(
                self.flint_bin_path, self.mcp_socket_path, auth.clone_peer()
            )
        self.acp_pool.append(slot^)
        self.active_pool_idx = len(self.acp_pool) - 1
        return self.active_pool_idx

    def _briefed_pooled(mut self, pool_idx: Int, role: UInt8, text: String) -> String:
        """Prepends the Studio role preamble + `.flint/memory/` digest for a pooled `PooledAcpSlot`."""
        self.active_role = role
        var cur_sid = self.acp_pool[pool_idx].client.session_id
        if (
            cur_sid.byte_length() > 0
            and cur_sid == self.acp_pool[pool_idx].briefed_session
            and self.acp_pool[pool_idx].briefed_role == role
        ):
            return text
        self.acp_pool[pool_idx].briefed_session = cur_sid
        self.acp_pool[pool_idx].briefed_role = role
        self.briefed_session = cur_sid
        self.briefed_role = role
        var r_idx = Int(role)
        if r_idx >= 0 and r_idx < len(self.role_session_ids):
            self.role_session_ids[r_idx] = cur_sid
        return session_preamble(role, self.workspace_root, self.memory_digest) + text

    def start_pooled_slot(
        mut self,
        pool_idx: Int,
        mut bus: AgentTelemetryBus,
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
    ) -> Bool:
        """Starts `self.acp_pool[pool_idx].client` (if not active) and dispatches its pending prompt if ready."""
        if pool_idx < 0 or pool_idx >= len(self.acp_pool):
            return False
        if not self.acp_pool[pool_idx].client.active():
            if self.acp_command.byte_length() == 0:
                return False
            if self.acp_source == AGENT_SOURCE_TOML and not is_project_agent_trusted(
                self.workspace_root, self.acp_command, self.trust_config_path
            ):
                var aid = self.acp_pool[pool_idx].agent_id
                self.acp_pool[pool_idx].pending_prompt = String()
                _ = toasts.push(
                    TOAST_ERROR,
                    "Untrusted flint.toml agent blocked",
                    "Workspace trust is required before running: " + self.acp_command,
                )
                bus.end_turn(aid, "error", now_sec)
                return False
            if not self.acp_pool[pool_idx].client.start(
                self.acp_command, self.workspace_root, self.stderr_path, now_sec
            ):
                var prob = self.acp_pool[pool_idx].client.problem
                var aid = self.acp_pool[pool_idx].agent_id
                self.acp_pool[pool_idx].pending_prompt = String()
                _ = toasts.push(TOAST_ERROR, "Could not start " + self.agent_label, prob, own_job=True)
                bus.end_turn(aid, "error", now_sec)
                return False
            self.acp_pool[pool_idx].swallow_done = 0
            self.acp_pool[pool_idx].swallowed_prompt_id = -1
            _ = toasts.push(TOAST_AGENT, "Starting " + self.agent_label, "Pooled stage session connecting")
        if (
            self.acp_pool[pool_idx].client.active()
            and self.acp_pool[pool_idx].client.state == ACP_READY
            and not self.acp_pool[pool_idx].client.busy()
            and self.acp_pool[pool_idx].pending_prompt.byte_length() > 0
        ):
            var q = self.acp_pool[pool_idx].pending_prompt
            var pr = self.acp_pool[pool_idx].pending_role
            var briefed = self._briefed_pooled(pool_idx, pr, q)
            if self.acp_pool[pool_idx].client.send_prompt(briefed, now_sec):
                self.acp_pool[pool_idx].pending_prompt = String()
                var s_idx = bus.find_session_index(self.acp_pool[pool_idx].agent_id)
                if s_idx >= 0 and self.acp_pool[pool_idx].client.session_id.byte_length() > 0:
                    bus.sessions[s_idx].acp_session_id = self.acp_pool[pool_idx].client.session_id
        return True

    def stop_all_pooled_slots(mut self):
        """Cleanly stops all pooled `acp_pool[idx]` workers."""
        for i in range(len(self.acp_pool)):
            if self.acp_pool[i].client.active():
                self.acp_pool[i].client.stop()
            self.acp_pool[i].pending_prompt = String()
            self.acp_pool[i].swallow_done = 0
            self.acp_pool[i].swallowed_prompt_id = -1

    def submit_director_stage(
        mut self,
        mut graph: DirectorGraph,
        stage_id: Int,
        checkpoint_tx_id: UInt64,
        checkpoint_step_id: Int,
        mut bus: AgentTelemetryBus,
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
        extra_context: String = "",
        defer_start: Bool = False,
    ) -> Int:
        """Starts `DirectorGraph` stage `stage_id` via cryptographic `begin_stage_authenticated`,
        acquires an authenticated `PooledAcpSlot` in `self.acp_pool`, and dispatches the stage turn
        strictly on `acp_pool[idx]` (eliminating the serial `self.acp` split-brain)."""
        var res = graph.begin_stage_authenticated(stage_id, checkpoint_tx_id, checkpoint_step_id)
        if not res[0]:
            _ = toasts.push(TOAST_WARN, "Director stage blocked", res[1])
            return -1
        if not self.agent_configured():
            if self.has_untrusted_project_agent():
                _ = toasts.push(
                    TOAST_WARN,
                    "Untrusted flint.toml agent blocked",
                    "Trust workspace agent explicitly before running: " + self.pending_untrusted_command,
                )
            return -1
        if self.acp_source == AGENT_SOURCE_TOML and not is_project_agent_trusted(
            self.workspace_root, self.acp_command, self.trust_config_path
        ):
            _ = toasts.push(
                TOAST_ERROR,
                "Untrusted flint.toml agent blocked",
                "Workspace trust is required before running: " + self.acp_command,
            )
            return -1
        var ident = res[2].copy()
        var role = graph.stage_role(stage_id)
        var aid = self._ensure_role_session(bus, role)
        bus.selected_agent_id = aid
        self.switch_role(role)
        self.active_director_stage = stage_id
        var idx = self.acquire_pooled_acp_session(role, stage_id, ident.session_id, ident.auth, aid)
        self.last_auth_session_id = ident.session_id
        self.last_auth_stage_id = stage_id
        comptime HEX_CHARS: String = "0123456789abcdef"
        var sec_hex = String("")
        for bi in range(len(ident.auth.secret)):
            var b = Int(ident.auth.secret[bi])
            sec_hex += String(HEX_CHARS[byte = (b >> 4) & 0xF])
            sec_hex += String(HEX_CHARS[byte = b & 0xF])
        self.last_auth_secret = sec_hex
        self.has_pending_mcp_auth_binding = True
        var prompt = graph.stage_prompt(stage_id)
        if extra_context.byte_length() > 0:
            var updated_prompt = extra_context + "\n" + prompt
            prompt = updated_prompt^
        _ = bus.begin_turn(aid, prompt, List[UInt8](), UInt64(0), now_sec)
        self.acp_pool[idx].agent_id = aid
        self.acp_pool[idx].pending_prompt = prompt
        self.acp_pool[idx].pending_role = role

        var rc = 0
        if (
            self.acp_pool[idx].client.active()
            and self.acp_pool[idx].client.state == ACP_READY
            and not self.acp_pool[idx].client.busy()
        ):
            var briefed = self._briefed_pooled(idx, role, prompt)
            if self.acp_pool[idx].client.send_prompt(briefed, now_sec):
                self.acp_pool[idx].pending_prompt = String()
                var s_idx = bus.find_session_index(aid)
                if s_idx >= 0 and self.acp_pool[idx].client.session_id.byte_length() > 0:
                    bus.sessions[s_idx].acp_session_id = self.acp_pool[idx].client.session_id
                rc = 1
        elif not defer_start:
            if not self.start_pooled_slot(idx, bus, toasts, now_sec):
                return -1
            rc = 1 if self.acp_pool[idx].pending_prompt.byte_length() == 0 else 0
        _ = graph.record_turn(stage_id)
        return rc

    def enqueue_critic_target(mut self, agent_id: UInt32, reason: String = "end_turn"):
        """Enqueues a completed ACP agent turn onto the FIFO post-turn critic queue (`#089`)."""
        self.pending_critic_agent_ids.append(agent_id)
        self.pending_critic_reasons.append(reason)
        self.auto_critic_pending = True

    def has_pending_critic(self) -> Bool:
        """True while any completed ACP turn (or legacy trigger) awaits post-turn critic evaluation."""
        return len(self.pending_critic_agent_ids) > 0 or self.auto_critic_pending

    def pop_next_critic_target(mut self) -> Tuple[Bool, UInt32, String]:
        """Pops the oldest pending `(agent_id, reason)` from the FIFO critic queue (`#089`)."""
        if len(self.pending_critic_agent_ids) > 0:
            var aid = self.pending_critic_agent_ids[0]
            var reason = self.pending_critic_reasons[0] if len(self.pending_critic_reasons) > 0 else String("end_turn")
            var rem_ids = List[UInt32](capacity=max(0, len(self.pending_critic_agent_ids) - 1))
            var rem_rsn = List[String](capacity=max(0, len(self.pending_critic_reasons) - 1))
            for i in range(1, len(self.pending_critic_agent_ids)):
                rem_ids.append(self.pending_critic_agent_ids[i])
                rem_rsn.append(self.pending_critic_reasons[i] if i < len(self.pending_critic_reasons) else String("end_turn"))
            self.pending_critic_agent_ids = rem_ids^
            self.pending_critic_reasons = rem_rsn^
            self.auto_critic_pending = len(self.pending_critic_agent_ids) > 0
            return (True, aid, reason)
        if self.auto_critic_pending:
            self.auto_critic_pending = False
            var fallback_reason = self.last_turn_completed_reason if self.last_turn_completed_reason.byte_length() > 0 else String("end_turn")
            return (True, UInt32(0), fallback_reason)
        return (False, UInt32(0), String())

    def stage_id_for_agent_id(self, agent_id: UInt32) -> Int:
        """Resolves `acp_pool[i].agent_id -> stage_id` (`-1` when unbound or interactive)."""
        if agent_id == UInt32(0):
            return -1
        for i in range(len(self.acp_pool)):
            if self.acp_pool[i].agent_id == agent_id and self.acp_pool[i].stage_id >= 0:
                return self.acp_pool[i].stage_id
        return -1

    def cancel_and_purge_sibling_slots(
        mut self,
        mut director: DirectorGraph,
        has_director: Bool,
        triggered_stage_id: Int = -1,
        triggered_agent_id: UInt32 = UInt32(0),
    ) -> List[UInt32]:
        """Cancels and purges all sibling running `acp_pool` slots and queued `pending_critic_agent_ids`
        when a critic gate triggers a stage rollback to a previous world checkpoint (`#089`), ensuring
        no sibling agent mutates the reverted checkpoint."""
        var cancelled_agents = List[UInt32]()
        var cancelled_slots = 0
        if has_director:
            _ = director.cancel_running_siblings(triggered_stage_id)
        for i in range(len(self.acp_pool)):
            var slot_sid = self.acp_pool[i].stage_id
            var slot_aid = self.acp_pool[i].agent_id
            var is_sibling = (slot_sid >= 0 and slot_sid != triggered_stage_id) or (
                triggered_agent_id != UInt32(0)
                and slot_aid != UInt32(0)
                and slot_aid != triggered_agent_id
                and (self.acp_pool[i].client.active() or self.acp_pool[i].pending_prompt.byte_length() > 0)
            )
            if not is_sibling:
                continue
            if self.acp_pool[i].client.active():
                self.acp_pool[i].client.stop()
            if self.acp_pool[i].secret_fd >= 0:
                close_hmac_secret_fd(self.acp_pool[i].secret_fd)
                self.acp_pool[i].secret_fd = -1
            self.acp_pool[i].pending_prompt = String()
            self.acp_pool[i].swallow_done = 0
            self.acp_pool[i].swallowed_prompt_id = -1
            self.acp_pool[i].stage_id = -1
            self.acp_pool[i].session_id = String()
            if slot_aid != UInt32(0):
                self._clear_followups_for_agent(slot_aid)
                cancelled_agents.append(slot_aid)
            cancelled_slots += 1
        # Purge all queued sibling critic turns so no stale completion runs against the reverted checkpoint
        for qi in range(len(self.pending_critic_agent_ids)):
            var qaid = self.pending_critic_agent_ids[qi]
            if qaid != UInt32(0) and qaid != triggered_agent_id:
                var dup = False
                for ci in range(len(cancelled_agents)):
                    if cancelled_agents[ci] == qaid:
                        dup = True
                        break
                if not dup:
                    cancelled_agents.append(qaid)
        self.pending_critic_agent_ids.clear()
        self.pending_critic_reasons.clear()
        self.auto_critic_pending = False
        self.last_rollback_cancelled_agents = cancelled_agents.copy()
        self.last_rollback_cancelled_slots = cancelled_slots
        return cancelled_agents^

    def evaluate_post_turn_critic(
        mut self,
        mut critic: AgentCritic,
        metrics: CriticMetrics,
        current_pixels: List[UInt32],
        w: Int,
        h: Int,
        mut director: DirectorGraph,
        has_director: Bool,
        mut toasts: ToastManager,
    ) -> Tuple[CriticVerdict, Int, UInt64, Int]:
        """Runs post-turn `AgentCritic.evaluate()` for the next FIFO completed agent turn (`#089`),
        mapping `acp_pool[i].agent_id -> stage_id` so concurrent Director stage completions are
        never misattributed. On critic rollback, cancels and purges all sibling running `acp_pool`
        slots and queued `pending_critic_agent_ids`.

        Returns `(verdict, next_stage_id, rollback_tx_id, rollback_step_id)`.
        """
        self.last_rollback_cancelled_agents.clear()
        self.last_rollback_cancelled_slots = 0
        var popped = self.pop_next_critic_target()
        var target_aid = popped[1] if popped[0] else UInt32(0)
        var verdict = critic.evaluate(metrics, current_pixels, w, h)
        var next_stage = -1
        var rb_tx = critic.baseline_tx_id
        var rb_step = critic.baseline_step_id
        var triggered_rollback = (not verdict.passed) and verdict.should_rollback
        var resolved_sid = -1
        if has_director:
            var sid = self.stage_id_for_agent_id(target_aid)
            if sid < 0:
                sid = director.active_running_stage()
            if sid < 0:
                sid = self.active_director_stage
            resolved_sid = sid
            if sid >= 0:
                var cp = director.stage_checkpoint(sid)
                if cp[0] != UInt64(0):
                    rb_tx = cp[0]
                    rb_step = cp[1]
                var art = DirectorArtifact(
                    ARTIFACT_SCENE_DIGEST,
                    sid,
                    sid + 1,
                    "Post-turn critic health=" + String(Int(verdict.health_score * 100.0)) + "%",
                    verdict.to_json(),
                    metrics.state_hash,
                )
                var comp = director.complete_stage(sid, verdict, art^)
                next_stage = comp[1]
                if self.active_director_stage == sid:
                    self.active_director_stage = -1
                if comp[0]:
                    _ = toasts.push(TOAST_SUCCESS, "Director Stage Passed", comp[2])
                else:
                    triggered_rollback = True
                    _ = toasts.push(TOAST_WARN, "Director Stage Rolled Back", comp[2])
        if triggered_rollback:
            _ = self.cancel_and_purge_sibling_slots(director, has_director, resolved_sid, target_aid)
        return (verdict^, next_stage, rb_tx, rb_step)

    def submit_prompt(
        mut self,
        mut bus: AgentTelemetryBus,
        agent_id: UInt32,
        role: UInt8,
        text: String,
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
        queue_if_busy: Bool = False,
    ) -> Int:
        """Hands a prompt from the Agents panel to the real agent, starting it if it is not
        running. The caller has already opened the turn. Returns 1 when sent, 0 when it waits for
        the agent to come up or (with `queue_if_busy`, as after a steer) for its turn to wind
        down; `poll_runtime` sends it then. -1 when no agent can take it."""
        if text.byte_length() == 0:
            return -1
        if role != self.active_role:
            self.switch_role(role)
        if not self.agent_configured():
            if self.has_untrusted_project_agent():
                _ = toasts.push(
                    TOAST_WARN,
                    "Untrusted flint.toml agent blocked",
                    "Trust workspace agent explicitly before running: " + self.pending_untrusted_command,
                )
            return -1
        if self.acp_source == AGENT_SOURCE_TOML and not is_project_agent_trusted(
            self.workspace_root, self.acp_command, self.trust_config_path
        ):
            _ = toasts.push(
                TOAST_ERROR,
                "Untrusted flint.toml agent blocked",
                "Workspace trust is required before running: " + self.acp_command,
            )
            bus.end_turn(agent_id, "error", now_sec)
            return -1
        # Keep the current owner until the prompt is accepted. A busy rejection
        # must leave cancellation and completion routed to the active agent.
        var idx = self._ensure_interactive_slot(role)
        if self.acp_pool[idx].client.active() and self.acp_pool[idx].client.state == ACP_READY and not self.acp_pool[idx].client.busy():
            var briefed = self._briefed_pooled(idx, role, text)
            if self.acp_pool[idx].client.send_prompt(briefed, now_sec):
                self.acp_agent_id = agent_id
                self.acp_pool[idx].agent_id = agent_id
                self.acp_pool[idx].pending_prompt = String()
                self.pending_prompt = String()
                var s_idx = bus.find_session_index(agent_id)
                if s_idx >= 0 and self.acp_pool[idx].client.session_id.byte_length() > 0:
                    bus.sessions[s_idx].acp_session_id = self.acp_pool[idx].client.session_id
                return 1
        if (
            self.acp_pool[idx].client.active()
            and self.acp_pool[idx].client.busy()
            and (queue_if_busy or (self.acp_pool[idx].swallow_done > 0 and self.acp_pool[idx].pending_prompt.byte_length() == 0))
        ):
            self.acp_agent_id = agent_id
            self.acp_pool[idx].agent_id = agent_id
            self.acp_pool[idx].pending_prompt = text
            self.acp_pool[idx].pending_role = role
            self.pending_prompt = text
            self.pending_role = role
            return 0
        if self.acp_pool[idx].client.active() and self.acp_pool[idx].client.busy():
            _ = toasts.push(TOAST_WARN, self.agent_label + " is busy", "Press Enter to steer it, or Shift+Enter to queue")
            bus.end_turn(agent_id, "busy", now_sec)
            return -1
        if not self.acp_pool[idx].client.active():
            if not self.acp_pool[idx].client.start(self.acp_command, self.workspace_root, self.stderr_path, now_sec):
                self.pending_prompt = String()
                self.acp_pool[idx].pending_prompt = String()
                var prob = self.acp_pool[idx].client.problem
                _ = toasts.push(TOAST_ERROR, "Could not start " + self.agent_label, prob, own_job=True)
                bus.end_turn(agent_id, "error", now_sec)
                return -1
            self.swallow_done = 0
            self._swallowed_prompt_id = -1
            self.acp_pool[idx].swallow_done = 0
            self.acp_pool[idx].swallowed_prompt_id = -1
            _ = toasts.push(TOAST_AGENT, "Starting " + self.agent_label, "Your request is sent once it connects")
        if self.acp_pool[idx].client.active() and self.acp_pool[idx].pending_prompt.byte_length() > 0 and not queue_if_busy:
            _ = toasts.push(TOAST_WARN, self.agent_label + " is busy", "Press Enter to steer it, or Shift+Enter to queue")
            bus.end_turn(agent_id, "busy", now_sec)
            return -1
        self.acp_agent_id = agent_id
        self.acp_pool[idx].agent_id = agent_id
        self.acp_pool[idx].pending_prompt = text
        self.acp_pool[idx].pending_role = role
        self.pending_prompt = text
        self.pending_role = role
        return 0

    def steer_cancel(mut self, mut bus: AgentTelemetryBus, agent_id: UInt32, now_sec: Float64 = 0.0):
        """Stops the running turn on `acp_pool[0]` to redirect the agent. The turn closes now as
        "steered"; the agent's own end of it, when it arrives, is not counted again."""
        if len(self.acp_pool) > 0:
            if self.acp_pool[0].client.busy() and (
                self.acp_pool[0].agent_id == 0
                or self.acp_pool[0].agent_id == agent_id
                or self.acp_agent_id == 0
                or self.acp_agent_id == agent_id
            ):
                if self.acp_pool[0].client.prompt_id != self.acp_pool[0].swallowed_prompt_id:
                    self.acp_pool[0].cancel_prompt(bus)
                    self.swallow_done = self.acp_pool[0].swallow_done
                    self._swallowed_prompt_id = self.acp_pool[0].swallowed_prompt_id
                self._drop_answered_acp_approvals(bus, agent_id)
        bus.end_turn(agent_id, "steered", now_sec)

    def queue_followup(mut self, agent_id: UInt32, role: UInt8, text: String):
        if text.byte_length() == 0:
            return
        self.followup_agents.append(agent_id)
        self.followup_roles.append(role)
        self.followup_texts.append(text)

    def followup_count(self) -> Int:
        return len(self.followup_texts)

    def remove_followup(mut self, index: Int) -> Bool:
        if index < 0 or index >= len(self.followup_texts):
            return False
        _ = self.followup_agents.pop(index)
        _ = self.followup_roles.pop(index)
        _ = self.followup_texts.pop(index)
        return True

    def clear_followups(mut self):
        self.followup_agents.clear()
        self.followup_roles.clear()
        self.followup_texts.clear()

    def _clear_followups_for_agent(mut self, agent_id: UInt32):
        if agent_id == 0:
            self.clear_followups()
            return
        var i = len(self.followup_texts) - 1
        while i >= 0:
            if self.followup_agents[i] == agent_id:
                _ = self.followup_agents.pop(i)
                _ = self.followup_roles.pop(i)
                _ = self.followup_texts.pop(i)
            i -= 1

    def take_ready_followup(mut self, bus: AgentTelemetryBus) -> Tuple[UInt32, UInt8, String]:
        """The next queued prompt once `acp_pool[0]` is free for it, else an empty text."""
        var has_slot0 = len(self.acp_pool) > 0
        var slot0_pending = self.acp_pool[0].pending_prompt.byte_length() > 0 if has_slot0 else False
        if len(self.followup_texts) == 0 or self.pending_prompt.byte_length() > 0 or slot0_pending:
            return (UInt32(0), ROLE_SCENE_BUILDER, String())
        var slot0_busy = self.acp_pool[0].client.busy() if has_slot0 else False
        var slot0_swallow = self.acp_pool[0].swallow_done if has_slot0 else 0
        if slot0_busy or slot0_swallow > 0 or self.swallow_done > 0:
            return (UInt32(0), ROLE_SCENE_BUILDER, String())
        var aid = self.followup_agents[0]
        var si = bus.find_session_index(aid)
        if si >= 0 and bus.sessions[si].is_busy():
            return (UInt32(0), ROLE_SCENE_BUILDER, String())
        var role = self.followup_roles[0]
        var text = self.followup_texts[0]
        _ = self.followup_agents.pop(0)
        _ = self.followup_roles.pop(0)
        _ = self.followup_texts.pop(0)
        return (aid, role, text^)

    def _flush_pending_prompt(mut self, mut bus: AgentTelemetryBus, mut toasts: ToastManager, now_sec: Float64):
        if len(self.acp_pool) > 0:
            if self.pending_prompt.byte_length() > 0 and self.acp_pool[0].pending_prompt.byte_length() == 0:
                self.acp_pool[0].pending_prompt = self.pending_prompt
                self.acp_pool[0].pending_role = self.pending_role
            self._flush_pooled_pending_prompt(0, bus, toasts, now_sec)
            self.pending_prompt = self.acp_pool[0].pending_prompt

    def start_acp_headless(
        mut self,
        mut bus: AgentTelemetryBus,
        role: UInt8 = ROLE_GAMEPLAY_CODER,
        cwd: String = ".",
        now_sec: Float64 = 0.0,
    ) -> UInt32:
        """Starts an in-memory headless ACP session on `acp_pool[0]` for deterministic tests without spawning a subprocess."""
        var aid = self._ensure_role_session(bus, role)
        var idx = self._ensure_interactive_slot(role, aid)
        self.acp_agent_id = aid
        self.active_role = role
        self.briefed_session = String()
        self.briefed_role = UInt8(255)
        self.swallow_done = 0
        self._swallowed_prompt_id = -1
        self.workspace_root = cwd
        self.acp_pool[idx].agent_id = aid
        self.acp_pool[idx].role = role
        self.acp_pool[idx].briefed_session = String()
        self.acp_pool[idx].briefed_role = UInt8(255)
        self.acp_pool[idx].swallow_done = 0
        self.acp_pool[idx].swallowed_prompt_id = -1
        self.acp_pool[idx].client.start_headless(cwd, now_sec)
        return aid

    def send_prompt(
        mut self,
        mut bus: AgentTelemetryBus,
        agent_id: UInt32,
        prompt: String,
        pre_world_lz4: List[UInt8] = List[UInt8](),
        pre_hash: UInt64 = 0,
        now_sec: Float64 = 0.0,
    ) -> Bool:
        if prompt.byte_length() == 0:
            return False
        var aid = agent_id
        if bus.find_session_index(aid) < 0:
            aid = self._ensure_role_session(bus, ROLE_SCENE_BUILDER)
        _ = bus.begin_turn(aid, prompt, pre_world_lz4, pre_hash, now_sec)
        bus.selected_agent_id = aid
        if len(self.acp_pool) > 0 and self.acp_pool[0].client.active() and (self.acp_agent_id == 0 or self.acp_agent_id == aid):
            self.acp_agent_id = aid
            self.acp_pool[0].agent_id = aid
            return self.acp_pool[0].client.send_prompt(prompt, now_sec)
        return True

    def cancel_active_turn(
        mut self,
        mut bus: AgentTelemetryBus,
        agent_id: UInt32,
        now_sec: Float64 = 0.0,
    ):
        if agent_id == 0 or self.acp_agent_id == 0 or self.acp_agent_id == agent_id:
            self.pending_prompt = String()
        for pi in range(len(self.acp_pool)):
            if agent_id == 0 or self.acp_pool[pi].agent_id == 0 or self.acp_pool[pi].agent_id == agent_id:
                if self.acp_pool[pi].client.busy() and self.acp_pool[pi].client.prompt_id != self.acp_pool[pi].swallowed_prompt_id:
                    self.acp_pool[pi].cancel_prompt(bus)
                    if pi == 0:
                        self.swallow_done = self.acp_pool[0].swallow_done
                        self._swallowed_prompt_id = self.acp_pool[0].swallowed_prompt_id
                    var target_aid = self.acp_pool[pi].agent_id if (agent_id == 0 and self.acp_pool[pi].agent_id != 0) else agent_id
                    self._drop_answered_acp_approvals(bus, target_aid)
                self.acp_pool[pi].pending_prompt = String()
        self._clear_followups_for_agent(agent_id)
        if self.demo.active and (agent_id == 0 or agent_id == self.demo.scene_agent_id or agent_id == self.demo.coder_agent_id):
            self.demo.active = False
        if agent_id == 0:
            for i in range(len(bus.sessions)):
                if bus.sessions[i].is_busy():
                    bus.end_turn(bus.sessions[i].agent_id, "cancelled", now_sec)
        else:
            bus.end_turn(agent_id, "cancelled", now_sec)

    def _flush_pooled_pending_prompt(
        mut self,
        pool_idx: Int,
        mut bus: AgentTelemetryBus,
        mut toasts: ToastManager,
        now_sec: Float64,
    ):
        if pool_idx < 0 or pool_idx >= len(self.acp_pool):
            return
        if self.acp_pool[pool_idx].pending_prompt.byte_length() == 0:
            return
        if self.acp_pool[pool_idx].client.state == ACP_FAILED or not self.acp_pool[pool_idx].client.active():
            var prob = self.acp_pool[pool_idx].client.problem
            var why = prob if prob.byte_length() > 0 else String("the pooled agent stopped")
            var aid = self.acp_pool[pool_idx].agent_id
            _ = toasts.push(TOAST_ERROR, self.agent_label + " did not start", why + " (log: " + self.stderr_path + ")", own_job=True)
            bus.end_turn(aid, "error", now_sec)
            self.acp_pool[pool_idx].pending_prompt = String()
            return
        if self.acp_pool[pool_idx].client.state != ACP_READY or self.acp_pool[pool_idx].client.busy():
            return
        var queued = self.acp_pool[pool_idx].pending_prompt
        var prole = self.acp_pool[pool_idx].pending_role
        var text = self._briefed_pooled(pool_idx, prole, queued)
        if self.acp_pool[pool_idx].client.send_prompt(text, now_sec):
            self.acp_pool[pool_idx].pending_prompt = String()
            var s_idx = bus.find_session_index(self.acp_pool[pool_idx].agent_id)
            if s_idx >= 0 and self.acp_pool[pool_idx].client.session_id.byte_length() > 0:
                bus.sessions[s_idx].acp_session_id = self.acp_pool[pool_idx].client.session_id

    def _find_pool_slot_for_approval(self, pa: PendingApproval) -> Int:
        """Locates the active `acp_pool[idx]` owning `pa.request_id_raw` (or matching `pa.agent_id`)."""
        var rid = pa.request_id_raw
        for i in range(len(self.acp_pool)):
            if not self.acp_pool[i].client.active():
                continue
            if pa.source == APPROVAL_SRC_ACP_PERM:
                if rid in self.acp_pool[i].client.open_permissions:
                    return i
            else:
                if self.acp_pool[i].client.is_open_service(rid):
                    return i
        for i in range(len(self.acp_pool)):
            if self.acp_pool[i].client.active() and pa.agent_id != UInt32(0) and self.acp_pool[i].agent_id == pa.agent_id:
                return i
        return -1

    def _answer_acp_approval_on_client(
        mut self,
        pool_idx: Int,
        mut bus: AgentTelemetryBus,
        pa: PendingApproval,
        approved: Bool,
        allow_turn: Bool,
        now_sec: Float64,
    ) -> Bool:
        if pool_idx < 0 or pool_idx >= len(self.acp_pool):
            return False
        if pa.source == APPROVAL_SRC_ACP_PERM:
            var opt: String
            if approved:
                opt = pa.option_allow_always if (allow_turn and pa.option_allow_always.byte_length() > 0) else pa.option_allow_once
                if opt.byte_length() == 0:
                    opt = pa.option_allow_always
            else:
                opt = pa.option_reject
            return self.acp_pool[pool_idx].client.answer_permission(pa.request_id_raw, opt)
        if pa.source == APPROVAL_SRC_ACP_WRITE:
            if not approved:
                var why = pa.reject_reason if pa.reject_reason.byte_length() > 0 else String("Rejected by user")
                return self.acp_pool[pool_idx].client.answer_service_error(pa.request_id_raw, ACP_ERR_REFUSED, why)
            var wr = self.write_approved_file(bus, pa, now_sec)
            if not wr[0]:
                return self.acp_pool[pool_idx].client.answer_service_error(pa.request_id_raw, ACP_ERR_REFUSED, wr[1])
            return self.acp_pool[pool_idx].client.answer_service(pa.request_id_raw, "{}")
        if pa.source == APPROVAL_SRC_ACP_RUN:
            return self.acp_pool[pool_idx].client.answer_service_error(pa.request_id_raw, ACP_ERR_REFUSED, "terminals are not supported")
        return False

    def answer_acp_approval(
        mut self,
        mut bus: AgentTelemetryBus,
        pa: PendingApproval,
        approved: Bool,
        allow_turn: Bool = False,
        now_sec: Float64 = 0.0,
    ) -> Bool:
        """Replies to a parked ACP permission or file-write proposal across pooled `acp_pool[idx]` slots."""
        if pa.request_id_raw.byte_length() == 0:
            return False
        var pidx = self._find_pool_slot_for_approval(pa)
        if pidx < 0:
            return False
        return self._answer_acp_approval_on_client(pidx, bus, pa, approved, allow_turn, now_sec)

    def write_approved_file(
        mut self,
        mut bus: AgentTelemetryBus,
        pa: PendingApproval,
        now_sec: Float64 = 0.0,
    ) -> Tuple[Bool, String]:
        """Writes an approved proposal (`pa.new_text`, possibly narrowed to the accepted hunks) to
        `pa.file_path` inside the workspace with `write_file_durable`, refusing when the file changed
        on disk since the proposal was shown. Records the code-edit step on success."""
        var cp: ConfinedPath
        try:
            cp = resolve_confined_path(self.workspace_root, pa.file_path)
        except e:
            return (False, "path rejected: " + String(e))
        var cur = read_confined_regular(cp)
        if cur[0] == SAFE_FS_OK:
            if not pa.file_existed or text_hash64(String(unsafe_from_utf8=cur[1])) != text_hash64(pa.old_text):
                return (False, "file changed on disk since the proposal; ask the agent to re-read it")
        elif cur[0] == SAFE_FS_MISSING:
            if pa.file_existed:
                return (False, "file was deleted since the proposal")
        else:
            return (False, "target is not a regular file")
        var w = write_confined_durable(cp, pa.new_text)
        if not w[0]:
            return (False, w[1])
        _ = bus.record_acp_file_edit(
            pa.agent_id, cp.rel(), pa.old_text, pa.new_text, pa.file_existed, now_sec,
            post_hash=text_hash64(pa.new_text),
        )
        return (True, String(""))

    def _drop_answered_acp_approvals(mut self, mut bus: AgentTelemetryBus, agent_id: UInt32):
        """Resolves queued ACP approvals whose request the client already answered (turn ended,
        cancelled, agent stopped) across all pooled `acp_pool[idx]` slots."""
        var i = len(bus.pending_approvals) - 1
        while i >= 0:
            var src = bus.pending_approvals[i].source
            var candidate = (
                not bus.pending_approvals[i].resolved
                and (agent_id == 0 or bus.pending_approvals[i].agent_id == agent_id)
                and src != APPROVAL_SRC_MCP_TOOL
            )
            if candidate:
                var rid = bus.pending_approvals[i].request_id_raw
                var appr_id = bus.pending_approvals[i].approval_id
                var still_open = False
                for pi in range(len(self.acp_pool)):
                    if not self.acp_pool[pi].client.active():
                        continue
                    var open_here = (
                        self.acp_pool[pi].client.is_open_service(rid)
                        if src != APPROVAL_SRC_ACP_PERM
                        else (rid in self.acp_pool[pi].client.open_permissions)
                    )
                    if open_here:
                        still_open = True
                        break
                if not still_open:
                    var res = bus.resolve_approval(appr_id, False, False, "Request no longer open")
                    if res[0]:
                        var si = bus.find_session_index(res[1].agent_id)
                        if si >= 0 and bus.first_pending_for_agent(res[1].agent_id) < 0:
                            var ti = bus.sessions[si].find_turn_index(bus.sessions[si].active_turn_id)
                            if ti < 0 or not bus.sessions[si].turns[ti].active:
                                bus.sessions[si].status = AGENT_STATUS_IDLE
                                bus.sessions[si].active_callout = String()
                                bus.sessions[si].active_progress = Float32(0.0)
                            elif bus.sessions[si].active_callout.startswith("Approve: "):
                                bus.sessions[si].active_callout = String("Thinking...")
            i -= 1

    def _ensure_role_session(mut self, mut bus: AgentTelemetryBus, role: UInt8) -> UInt32:
        for i in range(len(bus.sessions)):
            if bus.sessions[i].role == role:
                return bus.sessions[i].agent_id
        var pol = APPROVAL_STEP if role == ROLE_SCENE_BUILDER else APPROVAL_EDITS
        return bus.create_session(role, "", pol)

    # ---- ACP Event Drain -> AgentTelemetryBus + CodeDrawer + ToastManager ----

    def _drain_pooled_acp_events(
        mut self,
        pool_idx: Int,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
    ) -> Int:
        """Drains live ACP events from pooled worker `self.acp_pool[pool_idx]` into `AgentTelemetryBus`,
        `CodeDrawer`, and `ToastManager`."""
        if pool_idx < 0 or pool_idx >= len(self.acp_pool):
            return 0
        var evs = self.acp_pool[pool_idx].client.take_events()
        if len(evs) == 0:
            return 0
        var aid = self.acp_pool[pool_idx].agent_id
        if bus.find_session_index(aid) < 0:
            aid = self._ensure_role_session(bus, self.acp_pool[pool_idx].role)
            self.acp_pool[pool_idx].agent_id = aid

        var handled = 0
        for i in range(len(evs)):
            ref e = evs[i]
            self.acp_events_processed += 1
            handled += 1

            if e.kind == AE_READY:
                var si = bus.find_session_index(aid)
                if si >= 0:
                    bus.sessions[si].acp_session_id = self.acp_pool[pool_idx].client.session_id
                var aname = self.acp_pool[pool_idx].client.agent_name
                if aname.byte_length() == 0:
                    aname = String("Pooled Agent")
                _ = toasts.push(TOAST_AGENT, aname + " Connected", "Pooled stage session ready")

            elif e.kind == AE_THOUGHT:
                _ = bus.record_acp_thought(aid, e.text, now_sec)

            elif e.kind == AE_MESSAGE:
                var si = bus.find_session_index(aid)
                if si >= 0 and e.text.byte_length() > 0:
                    bus.sessions[si].active_callout = e.text

            elif e.kind == AE_PLAN:
                _ = bus.record_acp_plan(aid, e.entries, now_sec)
                _ = toasts.push(TOAST_AGENT, "Agent Plan Updated", String(len(e.entries)) + " step(s) planned")

            elif e.kind == AE_TOOL:
                var fpath = _extract_path_from_location(e.locations[0]) if len(e.locations) > 0 else e.path
                var ttl = e.title if e.title.byte_length() > 0 else String("Tool call")
                _ = bus.record_acp_tool_start(aid, e.id, ttl, e.tool_kind, fpath, now_sec)

            elif e.kind == AE_TOOL_UPDATE:
                var updated = bus.record_acp_tool_update(aid, e.id, e.status, e.text, e.text)
                if not updated and e.id.byte_length() > 0:
                    _ = bus.record_acp_tool_start(aid, e.id, e.title, e.tool_kind, e.path, now_sec)
                    _ = bus.record_acp_tool_update(aid, e.id, e.status, e.text, e.text)
                if e.status == "completed" and len(e.diffs) > 0:
                    _ = toasts.push(TOAST_AGENT, "Agent Edited File", e.diffs[0])

            elif e.kind == AE_FILE_PROPOSAL:
                if self.acp_pool[pool_idx].client.active() and self.acp_pool[pool_idx].swallow_done > 0:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_REFUSED, "Turn cancelled")
                    continue
                var snap = _acp_file_snapshot(self.workspace_root, e.path)
                if not snap[0]:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_INVALID_PARAMS, snap[4])
                    _ = toasts.push(TOAST_ERROR, "Agent File Write Refused", snap[4], own_job=True)
                    continue
                var rel = snap[1]
                var old_txt = snap[2]
                var existed = snap[3]
                _ = code_drawer.show_agent_proposal(rel, old_txt, e.text, e.request_id, split_mode=False)
                var pa = PendingApproval(0, aid, 0, APPROVAL_SRC_ACP_WRITE, "Write " + rel, "Proposed file diff ready in Code Drawer")
                pa.request_id_raw = e.request_id
                pa.file_path = rel
                pa.old_text = old_txt
                pa.new_text = e.text
                pa.file_existed = existed
                if bus.queue_approval(pa^) == 0:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_REFUSED, "too many pending approvals")
                    continue
                _ = toasts.push(TOAST_WARN, "Agent Proposes File Edit", rel, own_job=True)

            elif e.kind == AE_SERVICE:
                if e.kind_name == "fs/read_text_file":
                    var rd = read_agent_file(self.workspace_root, e.path)
                    if rd[0] != SAFE_FS_OK:
                        var code = ACP_ERR_NOT_FOUND if rd[0] == SAFE_FS_MISSING else ACP_ERR_REFUSED
                        _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, code, rd[2])
                    else:
                        var line_no = 0
                        var limit = 0
                        try:
                            if e.status.byte_length() > 0:
                                line_no = atol(e.status)
                            if e.stop_reason.byte_length() > 0:
                                limit = atol(e.stop_reason)
                        except:
                            pass
                        var txt = _slice_lines(String(unsafe_from_utf8=rd[1]), line_no, limit)
                        _ = self.acp_pool[pool_idx].client.answer_service(e.request_id, '{"content":' + json_quote(txt) + "}")
                else:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_REFUSED, "Flint Studio does not offer " + e.kind_name)

            elif e.kind == AE_PERMISSION:
                var ttl = e.title if e.title.byte_length() > 0 else String("Permission Request")
                if self.acp_pool[pool_idx].client.active() and self.acp_pool[pool_idx].swallow_done > 0:
                    _ = self.acp_pool[pool_idx].client.answer_permission(e.request_id, "")
                    ref slot = self.acp_pool[pool_idx]
                    if slot.cancelled_turn_id != 0:
                        _ = bus.record_acp_tool_start(
                            slot.cancelled_agent_id, e.id, ttl, e.tool_kind, e.path, now_sec,
                            rejected_turn_id=slot.cancelled_turn_id,
                        )
                    continue
                var sid = bus.record_acp_tool_start(aid, e.id, ttl, e.tool_kind, e.path, now_sec)
                var pa = PendingApproval(0, aid, sid, APPROVAL_SRC_ACP_PERM, ttl, "Agent requests permission (" + e.tool_kind + ")")
                pa.request_id_raw = e.request_id
                pa.tool_kind = e.tool_kind
                pa.option_allow_once = _first_option_of_kind(e.option_kinds, e.option_ids, "allow_once")
                pa.option_allow_always = _first_option_of_kind(e.option_kinds, e.option_ids, "allow_always")
                pa.option_reject = _first_option_of_kind(e.option_kinds, e.option_ids, "reject_once")
                if pa.option_reject.byte_length() == 0:
                    pa.option_reject = _first_option_of_kind(e.option_kinds, e.option_ids, "reject_always")
                var rej_opt = pa.option_reject
                if bus.queue_approval(pa^) == 0:
                    _ = self.acp_pool[pool_idx].client.answer_permission(e.request_id, rej_opt)
                    continue
                _ = toasts.push(TOAST_WARN, "Agent Permission Required", ttl, own_job=True)

            elif e.kind == AE_CMD_APPROVAL:
                if self.acp_pool[pool_idx].client.active() and self.acp_pool[pool_idx].swallow_done > 0:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_REFUSED, "Turn cancelled")
                    continue
                var cmd_title = e.title
                if cmd_title.byte_length() == 0 and len(e.argv) > 0:
                    for ai in range(len(e.argv)):
                        if ai > 0:
                            cmd_title += " "
                        cmd_title += e.argv[ai]
                var sid = bus.record_acp_tool_start(aid, e.request_id, "$ " + cmd_title, "execute", e.path, now_sec)
                var pa = PendingApproval(0, aid, sid, APPROVAL_SRC_ACP_RUN, "Run Command", cmd_title)
                pa.request_id_raw = e.request_id
                pa.tool_kind = "execute"
                if bus.queue_approval(pa^) == 0:
                    _ = self.acp_pool[pool_idx].client.answer_service_error(e.request_id, ACP_ERR_REFUSED, "too many pending approvals")
                    continue
                _ = toasts.push(TOAST_WARN, "Agent Wants to Run Command", cmd_title, own_job=True)

            elif e.kind == AE_DONE and self.acp_pool[pool_idx].swallow_done > 0:
                self.acp_pool[pool_idx].swallow_done -= 1
                self.acp_pool[pool_idx].swallowed_prompt_id = -1
                self._drop_answered_acp_approvals(bus, aid)
            elif e.kind == AE_DONE:
                self.acp_pool[pool_idx].swallowed_prompt_id = -1
                var reason = e.stop_reason if e.stop_reason.byte_length() > 0 else String("end_turn")
                self._drop_answered_acp_approvals(bus, aid)
                bus.end_turn(aid, reason, now_sec)
                self.last_turn_completed_seq += UInt64(1)
                self.last_turn_completed_reason = reason
                if reason == "end_turn":
                    self.enqueue_critic_target(aid, reason)
                    _ = toasts.push(TOAST_SUCCESS, "Agent Turn Complete", "Pooled stage ready for critic")
                else:
                    _ = toasts.push(TOAST_WARN, "Agent Turn Ended", reason)

            elif e.kind == AE_ERROR and self.acp_pool[pool_idx].client.active() and self.acp_pool[pool_idx].swallow_done > 0:
                self.acp_pool[pool_idx].swallow_done -= 1
                self.acp_pool[pool_idx].swallowed_prompt_id = -1
                self._drop_answered_acp_approvals(bus, aid)
            elif e.kind == AE_ERROR:
                self.acp_pool[pool_idx].swallow_done = 0
                self.acp_pool[pool_idx].swallowed_prompt_id = -1
                self._drop_answered_acp_approvals(bus, aid)
                bus.end_turn(aid, "error", now_sec)
                _ = toasts.push(TOAST_ERROR, "Agent Error", e.text, own_job=True)

        return handled

    def drain_acp_events(
        mut self,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
    ) -> Int:
        """Drains pending ACP events across the unified `acp_pool` (single-path ACP, `#089`)."""
        var total = 0
        for pi in range(len(self.acp_pool)):
            total += self._drain_pooled_acp_events(pi, bus, code_drawer, toasts, now_sec)
        if len(self.acp_pool) > 0:
            self.swallow_done = self.acp_pool[0].swallow_done
            self._swallowed_prompt_id = self.acp_pool[0].swallowed_prompt_id
        return total

    # ---- MCP v2 Event Drain -> AgentTelemetryBus + 3D Halos/Trails + Toasts ----

    def drain_mcp_events(
        mut self,
        mut bus: AgentTelemetryBus,
        events: List[McpToolEvent],
        mut toasts: ToastManager,
        now_sec: Float64 = 0.0,
    ) -> Int:
        var count = 0
        for i in range(len(events)):
            ref ev = events[i]
            self.mcp_events_processed += 1
            count += 1

            var aid = ev.agent_id
            if bus.find_session_index(aid) < 0:
                if self.acp_agent_id != 0 and bus.find_session_index(self.acp_agent_id) >= 0:
                    aid = self.acp_agent_id
                else:
                    aid = bus.ensure_external_mcp_session()

            var pdoc = _parse_json_str(ev.params_json)
            var rdoc = _parse_json_str(ev.result_json)

            var eid = ev.affected_entities[0] if len(ev.affected_entities) > 0 else -1
            if eid < 0 and rdoc.valid:
                eid = rdoc.integer(rdoc.object_get(rdoc.root, "entity_id"), -1)
            if eid < 0 and rdoc.valid:
                eid = rdoc.integer(rdoc.object_get(rdoc.root, "spawned_entity_id"), -1)
            if eid < 0 and pdoc.valid:
                eid = pdoc.integer(pdoc.object_get(pdoc.root, "entity_id"), -1)

            var has_pos = ev.has_world_pos
            var wpos = ev.world_pos
            if not has_pos and pdoc.valid:
                var pv = _extract_vec3_from_obj(pdoc, pdoc.root, "position")
                if pv[0]:
                    has_pos = True
                    wpos = pv[1]
                else:
                    var sv = _extract_vec3_from_obj(pdoc, pdoc.root, "goal")
                    if sv[0]:
                        has_pos = True
                        wpos = sv[1]

            var summary = _summarize_mcp_event(ev, pdoc, rdoc)
            if ev.replay_step_id != 0:
                # The approved call ran: finish the step that has been waiting on the user.
                _ = bus.complete_mcp_tool_step(
                    agent_id=aid,
                    step_id=ev.replay_step_id,
                    ok=ev.ok,
                    result_json=ev.result_json,
                    elapsed_ms=Float32(ev.elapsed_ms),
                    entity_id=eid,
                    world_pos=wpos,
                    has_world_pos=has_pos,
                    half_extents=ev.half_extents,
                )
                if not ev.ok:
                    _ = toasts.push(TOAST_ERROR, "Approved Call Failed", summary, own_job=True, action_entity_id=eid)
                continue
            var sid = bus.begin_mcp_tool_step(
                agent_id=aid,
                tool_name=ev.tool_name,
                summary=summary,
                params_json=ev.params_json,
                entity_id=eid,
                world_pos=wpos,
                has_world_pos=has_pos,
                prev_world_pos=ev.prev_world_pos,
                has_prev_world_pos=ev.has_prev_world_pos,
                half_extents=ev.half_extents,
                awaiting_approval=ev.blocked_by_gate,
                now_sec=now_sec,
            )

            if ev.blocked_by_gate:
                var pa = PendingApproval(0, aid, sid, APPROVAL_SRC_MCP_TOOL, summary, "Gated MCP tool: " + ev.tool_name)
                pa.tool_name = ev.tool_name
                pa.raw_payload_json = ev.params_json
                pa.mcp_client_key = ev.effective_client_key()
                var gk = _ghost_kind_for_mcp_tool(ev.tool_name)
                if gk != GHOST_NONE and has_pos:
                    var accent = agent_role_accent_rgba8(ROLE_SCENE_BUILDER)
                    var sidx = bus.find_session_index(aid)
                    if sidx >= 0:
                        accent = bus.sessions[sidx].accent_rgba8
                    pa.ghost = AgentGhostPreview(
                        kind=gk,
                        agent_id=aid,
                        step_id=sid,
                        entity_id=eid,
                        label=summary,
                        target_pos=wpos,
                        half_extents=ev.half_extents,
                        accent_rgba8=accent,
                        from_pos=ev.prev_world_pos,
                        has_from_pos=ev.has_prev_world_pos,
                    )
                _ = bus.queue_approval(pa^)
                _ = toasts.push(TOAST_WARN, "Approval Needed", summary, own_job=True, action_entity_id=eid)
                continue

            var cap_path = String("")
            var flip_val = Float32(-1.0)
            if ev.tool_name == "render.capture_viewport" and rdoc.valid:
                cap_path = rdoc.text(rdoc.object_get(rdoc.root, "output_path"), "")
                var flip_node = rdoc.object_get(rdoc.root, "flip_mean")
                if flip_node >= 0 and rdoc.nodes[flip_node].kind == 2:
                    flip_val = Float32(rdoc.nodes[flip_node].number)

            _ = bus.complete_mcp_tool_step(
                agent_id=aid,
                step_id=sid,
                ok=ev.ok,
                result_json=ev.result_json,
                elapsed_ms=Float32(ev.elapsed_ms),
                entity_id=eid,
                world_pos=wpos,
                has_world_pos=has_pos,
                half_extents=ev.half_extents,
                capture_png_path=cap_path,
                flip_score=flip_val,
            )

            if not ev.ok:
                _ = toasts.push(TOAST_ERROR, "MCP Tool Failed", summary, own_job=True, action_entity_id=eid)
            elif ev.is_mutating:
                var is_milestone = (
                    ev.tool_name == "scene.save"
                    or ev.tool_name == "scene.load"
                    or ev.tool_name == "code.build_hot_reload"
                    or ev.tool_name == "nav.bake"
                    or ev.tool_name == "project.package"
                )
                if is_milestone or (now_sec - self._last_mcp_toast_sec) >= 1.5 or now_sec < self._last_mcp_toast_sec:
                    _ = toasts.push(TOAST_AGENT, summary, ev.tool_name, action_entity_id=eid)
                    self._last_mcp_toast_sec = now_sec

        return count

    # ---- Background Build/Test Job Polling -> CodeDrawer + Bus + Toasts ----

    def poll_jobs(
        mut self,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
        now_sec: Float64 = -1.0,
    ) -> Int:
        var finished = self.jobs.poll_all(now_sec)
        if self.jobs.has_running_build():
            code_drawer.set_build_status(BUILD_STATUS_BUILDING, self.build_generation)

        for fi in range(len(finished)):
            var jid = finished[fi]
            var idx = self.jobs.find_index(jid)
            if idx < 0:
                continue
            ref job = self.jobs.jobs[idx]
            if job.kind == JOB_KIND_BUILD_SO:
                var diags = self.jobs.latest_diagnostics()
                code_drawer.problems.clear_source(DIAG_SRC_BUILD)
                for di in range(len(diags)):
                    code_drawer.problems.add(diags[di])
                var errs = code_drawer.problems.error_count()
                var warns = code_drawer.problems.warning_count()
                if job.state == JOB_SUCCEEDED and errs == 0:
                    self.build_generation += 1
                    code_drawer.set_build_status(BUILD_STATUS_OK, self.build_generation, 0, warns)
                    _ = toasts.push(TOAST_SUCCESS, "Hot-Reload Complete", "Build gen " + String(self.build_generation), own_job=True)
                elif job.state == JOB_FAILED or errs > 0:
                    code_drawer.set_build_status(BUILD_STATUS_ERROR, self.build_generation, max(1, errs), warns)
                    _ = toasts.push(TOAST_ERROR, "Build Failed", String(max(1, errs)) + " error(s) in Problems", own_job=True)

            # Mirror build job completion into active coder session timeline if one exists
            var coder_si = -1
            for si in range(len(bus.sessions)):
                if bus.sessions[si].role == ROLE_GAMEPLAY_CODER:
                    coder_si = si
                    break
            if coder_si >= 0:
                var cid = bus.sessions[coder_si].agent_id
                var st_id = bus.begin_mcp_tool_step(
                    cid, "code.build_hot_reload", job.title, "{}",
                    now_sec=now_sec if now_sec >= 0.0 else 0.0,
                )
                var ok = job.state == JOB_SUCCEEDED
                _ = bus.complete_mcp_tool_step(
                    cid, st_id, ok, '{"exit_code":' + String(job.exit_code) + "}",
                    elapsed_ms=Float32(job.elapsed_sec(now_sec) * 1000.0),
                )
                var s_idx = bus.sessions[coder_si].find_step_index(st_id)
                if s_idx >= 0:
                    bus.sessions[coder_si].steps[s_idx].kind = ACT_BUILD_HOTRELOAD
                    bus.sessions[coder_si].steps[s_idx].terminal_tail = job.output_text()

        # Harvested: the job list stays bounded (`JobRunner.prune_finished` keeps the newest few).
        if len(finished) > 0:
            self.jobs.prune_finished()
        return len(finished)

    # ---- Deterministic Visual Agent Showcase Fixture (Gallery & Instant Demo) ----

    def seed_demo_agent_showcase(
        mut self,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        target_eid: Int,
        target_pos: Vec3,
        prev_pos: Vec3,
    ):
        """Populates a deterministic, visually rich Visual Agent Theatre state:
        - Active Scene Builder with 4-item plan (2 done, 1 active), 3D breadcrumb trail,
          glowing ghost transform preview, Bézier tether, world-space callout & [Approve]/[Reject] banner
        - Completed Gameplay Coder turn with a real multi-hunk Mojo diff in CodeDrawer + diagnostics."""
        bus = AgentTelemetryBus()
        bus.theatre_overlays_enabled = True
        bus.theatre_time_sec = Float32(1.45)

        # 1. Active Scene Builder session
        var scene_aid = bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_STEP)
        _ = bus.begin_turn(
            scene_aid,
            "Stage warm key lighting, align hero prop, and preview rim accent placement",
            _str_to_bytes("FLINT_DEMO_PRE_TURN"),
            UInt64(0x1001),
            0.0,
        )
        _ = bus.record_acp_thought(
            scene_aid,
            "Framing hero MaterialOrb against colonnade silhouette; adding warm key + cyan rim accent.",
            0.1,
        )
        var plan = List[String]()
        plan.append("[completed] Inspect scene bounds & hero silhouette")
        plan.append("[completed] Align hero prop & warm key light")
        plan.append("[in_progress] Preview Rim_Cyan accent placement (awaiting approval)")
        plan.append("[pending] Capture viewport & verify FLIP < 0.01")
        _ = bus.record_acp_plan(scene_aid, plan, 0.2)

        # Completed spawn step + transform step so 3D breadcrumb trail & Time-Travel scrubber shine
        var st_spawn = bus.begin_mcp_tool_step(
            agent_id=scene_aid,
            tool_name="ecs.spawn_entity",
            summary="Spawned Key_Warm SpotLight",
            params_json='{"name":"Key_Warm","position":[' + String(Float64(prev_pos.x)) + "," + String(Float64(prev_pos.y)) + "," + String(Float64(prev_pos.z)) + "]}",
            entity_id=target_eid,
            world_pos=prev_pos,
            has_world_pos=True,
            half_extents=Vec3(0.55, 0.55, 0.55),
            pre_world_lz4=_str_to_bytes("FLINT_DEMO_PRE_1"),
            pre_hash=UInt64(0x1001),
            now_sec=0.4,
        )
        _ = bus.complete_mcp_tool_step(
            agent_id=scene_aid,
            step_id=st_spawn,
            ok=True,
            result_json='{"ok":true,"entity_id":' + String(target_eid) + "}",
            elapsed_ms=Float32(4.2),
            tx_id=UInt64(101),
            entity_id=target_eid,
            world_pos=prev_pos,
            has_world_pos=True,
            half_extents=Vec3(0.55, 0.55, 0.55),
            post_world_lz4=_str_to_bytes("FLINT_DEMO_POST_1"),
            post_hash=UInt64(0x1002),
        )

        var st_move = bus.begin_mcp_tool_step(
            agent_id=scene_aid,
            tool_name="entity.set_transform",
            summary="Aligned Hero Prop #" + String(target_eid),
            params_json='{"entity_id":' + String(target_eid) + ',"position":[' + String(Float64(target_pos.x)) + "," + String(Float64(target_pos.y)) + "," + String(Float64(target_pos.z)) + "]}",
            entity_id=target_eid,
            world_pos=target_pos,
            has_world_pos=True,
            prev_world_pos=prev_pos,
            has_prev_world_pos=True,
            half_extents=Vec3(0.65, 0.65, 0.65),
            pre_world_lz4=_str_to_bytes("FLINT_DEMO_POST_1"),
            pre_hash=UInt64(0x1002),
            now_sec=0.9,
        )
        _ = bus.complete_mcp_tool_step(
            agent_id=scene_aid,
            step_id=st_move,
            ok=True,
            result_json='{"ok":true,"entity_id":' + String(target_eid) + "}",
            elapsed_ms=Float32(2.6),
            tx_id=UInt64(102),
            entity_id=target_eid,
            world_pos=target_pos,
            has_world_pos=True,
            half_extents=Vec3(0.65, 0.65, 0.65),
            post_world_lz4=_str_to_bytes("FLINT_DEMO_POST_2"),
            post_hash=UInt64(0x1003),
        )

        # Pending gated step with glowing 3D ghost wireframe + approval banner
        var ghost_pos = target_pos + Vec3(Float32(1.25), Float32(0.55), Float32(-0.55))
        var st_gate = bus.begin_mcp_tool_step(
            agent_id=scene_aid,
            tool_name="entity.set_transform",
            summary="Stage Rim_Cyan Accent Light",
            params_json='{"entity_id":' + String(target_eid) + ',"position":[' + String(Float64(ghost_pos.x)) + "," + String(Float64(ghost_pos.y)) + "," + String(Float64(ghost_pos.z)) + '],"intensity":4.2}',
            entity_id=target_eid,
            world_pos=ghost_pos,
            has_world_pos=True,
            prev_world_pos=target_pos,
            has_prev_world_pos=True,
            half_extents=Vec3(0.60, 0.60, 0.60),
            pre_world_lz4=_str_to_bytes("FLINT_DEMO_POST_2"),
            pre_hash=UInt64(0x1003),
            awaiting_approval=True,
            now_sec=1.3,
        )
        var pa = PendingApproval(
            0, scene_aid, st_gate, APPROVAL_SRC_MCP_TOOL,
            "Stage Rim_Cyan Light",
            "Place accent light +1.25m X, +0.55m Y above hero prop",
        )
        pa.tool_name = "entity.set_transform"
        pa.raw_payload_json = '{"entity_id":' + String(target_eid) + ',"delta":[+1.25, +0.55, -0.55],"rim_color":[0.22,0.74,0.97]}'
        pa.ghost = AgentGhostPreview(
            kind=GHOST_TRANSFORM,
            agent_id=scene_aid,
            step_id=st_gate,
            entity_id=target_eid,
            label="Rim_Cyan",
            target_pos=ghost_pos,
            target_rot=Quat.identity(),
            half_extents=Vec3(0.60, 0.60, 0.60),
            accent_rgba8=agent_role_accent_rgba8(ROLE_SCENE_BUILDER),
            from_pos=target_pos,
            has_from_pos=True,
        )
        _ = bus.queue_approval(pa^)

        # 2. Gameplay Coder completed turn + multi-hunk Mojo diff in CodeDrawer + diagnostics
        var coder_aid = bus.create_session(ROLE_GAMEPLAY_CODER, "Gameplay Coder", APPROVAL_EDITS)
        _ = bus.begin_turn(coder_aid, "Tune coyote time & dash cooldown in hero_controller.mojo", _str_to_bytes("FLINT_DEMO_POST_2"), UInt64(0x1003), 0.5)
        var old_src = _demo_controller_old_source()
        var new_src = _demo_controller_new_source()
        var script_path = "scripts/hero_controller.mojo"
        _ = bus.record_acp_file_edit(coder_aid, script_path, old_src, new_src, True, 0.8, Float32(18.4))
        bus.end_turn(coder_aid, "end_turn", 1.1)

        _ = code_drawer.show_agent_proposal(script_path, old_src, new_src, "demo_proposal_1", split_mode=False)
        code_drawer.view_mode = CODE_MODE_DIFF_UNIFIED
        code_drawer.problems.clear()
        code_drawer.problems.add(
            Diagnostic(
                DIAG_SRC_BUILD,
                DIAG_WARNING,
                script_path,
                22,
                5,
                "dash_cooldown clamped to 0.0; consider exposing dash_duration as a comptime constant",
            )
        )
        code_drawer.problems.add(
            Diagnostic(
                DIAG_SRC_AGENT,
                DIAG_INFO,
                script_path,
                3,
                1,
                "Gameplay Coder: extracted HERO_COYOTE_SEC (0.12s) and HERO_JUMP_IMPULSE (8.4) for Inspector tuning",
            )
        )
        self.build_generation = 2
        code_drawer.set_build_status(BUILD_STATUS_OK, 2, 0, 1)

        # Keep Scene Builder selected so Mission Control opens directly onto active turn + approval banner
        bus.selected_agent_id = scene_aid

    # ---- Interactive Scripted Live Demo Playback ----

    def start_scripted_demo(
        mut self,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
        target_eid: Int,
        target_pos: Vec3,
        prev_pos: Vec3,
    ):
        """Starts a deterministic live multi-step visual agent demo playable in real time."""
        bus = AgentTelemetryBus()
        bus.theatre_overlays_enabled = True
        self.demo = ScriptedDemoState()
        self.demo.active = True
        self.demo.elapsed_sec = Float32(0.0)
        self.demo.stage = 0
        self.demo.target_eid = target_eid
        self.demo.target_pos = target_pos
        self.demo.prev_pos = prev_pos
        self.demo.scene_agent_id = bus.create_session(ROLE_SCENE_BUILDER, "Scene Builder", APPROVAL_STEP)
        self.demo.coder_agent_id = bus.create_session(ROLE_GAMEPLAY_CODER, "Gameplay Coder", APPROVAL_EDITS)
        bus.selected_agent_id = self.demo.scene_agent_id
        _ = code_drawer.open_source("scripts/hero_controller.mojo", _demo_controller_old_source(), _demo_controller_old_source())
        _ = toasts.push(TOAST_AGENT, "Visual Agent Demo Started", "Watch Scene Builder & Gameplay Coder live")

    def tick_scripted_demo(
        mut self,
        dt: Float32,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
    ) -> Bool:
        """Advances scripted demo playback by `dt`; returns True while demo is still progressing."""
        if not self.demo.active:
            return False
        var safe_dt = Float32(0.0) if (not isfinite(dt) or dt < Float32(0.0)) else min(dt, Float32(0.1))
        self.demo.elapsed_sec += safe_dt
        var t = self.demo.elapsed_sec

        if self.demo.stage == 0:
            _ = bus.begin_turn(self.demo.scene_agent_id, "Stage hero lighting & align prop", _str_to_bytes("DEMO_T0"), UInt64(5001), Float64(t))
            _ = bus.record_acp_thought(self.demo.scene_agent_id, "Scanning scene bounds & selecting hero focal point...", Float64(t))
            var plan = List[String]()
            plan.append("[in_progress] Spawn Key_Warm spotlight")
            plan.append("[pending] Align hero prop transform")
            plan.append("[pending] Propose Rim_Cyan accent placement")
            plan.append("[pending] Tune hero controller & hot-reload")
            _ = bus.record_acp_plan(self.demo.scene_agent_id, plan, Float64(t))
            self.demo.stage = 1
            return True

        if self.demo.stage == 1 and t >= Float32(0.6):
            var sid = bus.begin_mcp_tool_step(
                self.demo.scene_agent_id, "ecs.spawn_entity", "Spawned Key_Warm SpotLight",
                '{"name":"Key_Warm"}', entity_id=self.demo.target_eid,
                world_pos=self.demo.prev_pos, has_world_pos=True,
                pre_world_lz4=_str_to_bytes("DEMO_T0"), pre_hash=UInt64(5001), now_sec=Float64(t),
            )
            _ = bus.complete_mcp_tool_step(
                self.demo.scene_agent_id, sid, True, '{"ok":true}', Float32(3.4), UInt64(201),
                entity_id=self.demo.target_eid, world_pos=self.demo.prev_pos, has_world_pos=True,
                post_world_lz4=_str_to_bytes("DEMO_T1"), post_hash=UInt64(5002),
            )
            self.demo.spawn_step_id = sid
            _ = toasts.push(TOAST_AGENT, "Spawned Key_Warm SpotLight", "Scene Builder")
            self.demo.stage = 2
            return True

        if self.demo.stage == 2 and t >= Float32(1.4):
            var plan = List[String]()
            plan.append("[completed] Spawn Key_Warm spotlight")
            plan.append("[completed] Align hero prop transform")
            plan.append("[in_progress] Propose Rim_Cyan accent placement")
            plan.append("[pending] Tune hero controller & hot-reload")
            _ = bus.record_acp_plan(self.demo.scene_agent_id, plan, Float64(t))
            var sid = bus.begin_mcp_tool_step(
                self.demo.scene_agent_id, "entity.set_transform", "Aligned Hero Prop",
                '{"entity_id":' + String(self.demo.target_eid) + "}",
                entity_id=self.demo.target_eid, world_pos=self.demo.target_pos, has_world_pos=True,
                prev_world_pos=self.demo.prev_pos, has_prev_world_pos=True,
                pre_world_lz4=_str_to_bytes("DEMO_T1"), pre_hash=UInt64(5002), now_sec=Float64(t),
            )
            _ = bus.complete_mcp_tool_step(
                self.demo.scene_agent_id, sid, True, '{"ok":true}', Float32(2.1), UInt64(202),
                entity_id=self.demo.target_eid, world_pos=self.demo.target_pos, has_world_pos=True,
                post_world_lz4=_str_to_bytes("DEMO_T2"), post_hash=UInt64(5003),
            )
            self.demo.move_step_id = sid
            self.demo.stage = 3
            return True

        if self.demo.stage == 3 and t >= Float32(2.2):
            var gpos = self.demo.target_pos + Vec3(Float32(1.2), Float32(0.5), Float32(-0.5))
            var sid = bus.begin_mcp_tool_step(
                self.demo.scene_agent_id, "entity.set_transform", "Stage Rim_Cyan Light",
                '{"entity_id":' + String(self.demo.target_eid) + ',"rim_intensity":4.2}',
                entity_id=self.demo.target_eid, world_pos=gpos, has_world_pos=True,
                prev_world_pos=self.demo.target_pos, has_prev_world_pos=True,
                awaiting_approval=True, now_sec=Float64(t),
            )
            var pa = PendingApproval(0, self.demo.scene_agent_id, sid, APPROVAL_SRC_MCP_TOOL, "Stage Rim_Cyan Light", "Approve ghost placement in 3D viewport")
            pa.tool_name = "entity.set_transform"
            pa.raw_payload_json = '{"delta":[+1.2,+0.5,-0.5],"rim_intensity":4.2}'
            pa.ghost = AgentGhostPreview(
                kind=GHOST_TRANSFORM, agent_id=self.demo.scene_agent_id, step_id=sid,
                entity_id=self.demo.target_eid, label="Rim_Cyan", target_pos=gpos,
                accent_rgba8=agent_role_accent_rgba8(ROLE_SCENE_BUILDER),
                from_pos=self.demo.target_pos, has_from_pos=True,
            )
            self.demo.last_approval_id = bus.queue_approval(pa^)
            _ = toasts.push(TOAST_WARN, "Approval Needed", "Stage Rim_Cyan Light", own_job=True)
            self.demo.stage = 4
            return True

        if self.demo.stage == 4 and t >= Float32(3.2):
            var old_s = _demo_controller_old_source()
            var new_s = _demo_controller_new_source()
            var spath = "scripts/hero_controller.mojo"
            _ = bus.begin_turn(self.demo.coder_agent_id, "Tune coyote time & dash cooldown", _str_to_bytes("DEMO_T2"), UInt64(5003), Float64(t))
            _ = bus.record_acp_file_edit(self.demo.coder_agent_id, spath, old_s, new_s, True, Float64(t), Float32(14.0))
            bus.end_turn(self.demo.coder_agent_id, "end_turn", Float64(t))
            _ = code_drawer.show_agent_proposal(spath, old_s, new_s, "demo_live_1", split_mode=False)
            var jid = self.jobs.add_mock_job(JOB_KIND_BUILD_SO, "Build game library", self.workspace_root)
            var ji = self.jobs.find_index(jid)
            if ji >= 0:
                self.jobs.jobs[ji].feed_mock_output("scripts/hero_controller.mojo:22:5: warning: dash_cooldown clamped\n", 0, Float64(t))
            _ = self.poll_jobs(bus, code_drawer, toasts, Float64(t))
            self.demo.stage = 5
            self.demo.active = False
            return False

        return self.demo.active

    def poll_runtime(
        mut self,
        mut bus: AgentTelemetryBus,
        mut code_drawer: CodeDrawer,
        mut toasts: ToastManager,
        now_sec: Float64,
        dt: Float32,
    ):
        """Per-frame Studio runtime pump: polls unified `acp_pool`, background jobs, scripted demo, and trail decay."""
        for pi in range(len(self.acp_pool)):
            if self.acp_pool[pi].client.active():
                self.acp_pool[pi].client.pump(now_sec)
                _ = self._drain_pooled_acp_events(pi, bus, code_drawer, toasts, now_sec)
                self._flush_pooled_pending_prompt(pi, bus, toasts, now_sec)
            elif self.acp_pool[pi].pending_prompt.byte_length() > 0:
                self._flush_pooled_pending_prompt(pi, bus, toasts, now_sec)
            else:
                _ = self.acp_pool[pi].client.proc.poll_reap()
        if len(self.acp_pool) > 0:
            self.pending_prompt = self.acp_pool[0].pending_prompt
            self.swallow_done = self.acp_pool[0].swallow_done
            self._swallowed_prompt_id = self.acp_pool[0].swallowed_prompt_id
        _ = self.poll_jobs(bus, code_drawer, toasts, now_sec)
        if self.demo.active:
            _ = self.tick_scripted_demo(dt, bus, code_drawer, toasts)
        bus.tick(dt)
