"""Multi-Role ACP Director DAG & Capability-Scoped Stage Orchestrator (`flint.studio.agent_director`).

Replaces ungated single-session loops with a strict, checkpointed 4-stage DAG:
  `Layout` (Scene Builder) -> `LookDev` (Lookdev Artist) -> `Gameplay` (Gameplay Coder) -> `QA Playtest` (QA Playtester)
with:
  - Per-role MCP tool allowlists (`role_allows_mcp_tool`), ensuring QA Playtester cannot mutate
    scene/code state and each specialist stays inside its capability boundary.
  - Strict per-stage and global turn budgets (NEVER ungated YOLO!).
  - Explicit workspace trust requirement before autonomous execution.
  - Mandatory `EditorTransaction` stage boundaries (`checkpoint_tx_id`, `checkpoint_step_id`).
  - Typed artifact handoffs (`SceneDigest`, `MultiviewCritique`, `FlrpRepro`, `FittedMaterial`, `WebBuild`)
    and conditional critic-gated retry edges (e.g., `QA Playtest` failure rolls back and routes
    repro artifacts to `Gameplay Coder` up to `max_retries`).
"""
from std.collections import List
from std.ffi import external_call
from std.math import max, min
from flint.app.engine_app import Resource
from flint.assets.json_write import json_quote
from flint.devtools.mcp_transport import mcp_tool_is_mutating, pid_is_descendant_of
from flint.devtools.mcp_auth import (
    McpSessionAuth,
    hmac_sha256_hex,
    sign_mcp_envelope,
    verify_mcp_envelope,
)
from flint.studio.agent_bus import (
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
    agent_role_short_tag,
)
from flint.studio.agent_critic import CriticVerdict

# Canonical Director DAG Stage Indices
comptime DIRECTOR_STAGE_LAYOUT: Int = 0
comptime DIRECTOR_STAGE_LOOKDEV: Int = 1
comptime DIRECTOR_STAGE_GAMEPLAY: Int = 2
comptime DIRECTOR_STAGE_QA_PLAYTEST: Int = 3
comptime DIRECTOR_STAGE_AUDIO: Int = 4

# Per-Stage Resource-Domain Lock Bitmasks (replaces global single-stage bottleneck)
comptime AGENT_DOMAIN_NONE: UInt32 = 0
comptime AGENT_DOMAIN_SCENE: UInt32 = 1 << 0
comptime AGENT_DOMAIN_LIGHTING: UInt32 = 1 << 1
comptime AGENT_DOMAIN_AUDIO: UInt32 = 1 << 2
comptime AGENT_DOMAIN_CODE: UInt32 = 1 << 3
comptime AGENT_DOMAIN_QA: UInt32 = 1 << 4


def default_domain_mask_for_role(role: UInt8) -> UInt32:
    """Maps a specialist role to its default resource-domain lock bitmask."""
    if role == ROLE_SCENE_BUILDER:
        return AGENT_DOMAIN_SCENE
    if role == ROLE_LOOKDEV_ARTIST:
        return AGENT_DOMAIN_LIGHTING
    if role == ROLE_GAMEPLAY_CODER:
        return AGENT_DOMAIN_CODE
    if role == ROLE_QA_PLAYTESTER:
        return AGENT_DOMAIN_QA
    return AGENT_DOMAIN_SCENE


def agent_domain_names(mask: UInt32) -> String:
    """Formats a resource-domain lock bitmask for audit logs and Studio UI pills."""
    var out = String("")
    if (mask & AGENT_DOMAIN_SCENE) != 0:
        out += "scene"
    if (mask & AGENT_DOMAIN_LIGHTING) != 0:
        if out.byte_length() > 0:
            out += "|"
        out += "lighting"
    if (mask & AGENT_DOMAIN_AUDIO) != 0:
        if out.byte_length() > 0:
            out += "|"
        out += "audio"
    if (mask & AGENT_DOMAIN_CODE) != 0:
        if out.byte_length() > 0:
            out += "|"
        out += "code"
    if (mask & AGENT_DOMAIN_QA) != 0:
        if out.byte_length() > 0:
            out += "|"
        out += "qa"
    return out if out.byte_length() > 0 else String("none")


struct AgentSessionIdentity(Copyable, Movable):
    """Cryptographically bound per-session agent identity with FIPS 198-1 HMAC-SHA256
    envelope verification and monotonic anti-replay sequence protection."""
    var role: UInt8
    var session_id: String
    var stage_id: Int
    var domain_mask: UInt32
    var hmac_verified: Bool
    var auth_seq: UInt64
    var key_fingerprint: String
    var auth: McpSessionAuth
    var peer_pid: Int
    var secret_fd: Int

    def __init__(
        out self,
        role: UInt8 = ROLE_SCENE_BUILDER,
        session_id: String = "",
        stage_id: Int = -1,
        domain_mask: UInt32 = AGENT_DOMAIN_NONE,
        hmac_verified: Bool = False,
        key_seed: UInt64 = 0,
    ):
        self.role = role
        self.session_id = session_id
        self.stage_id = stage_id
        self.domain_mask = domain_mask if domain_mask != AGENT_DOMAIN_NONE else default_domain_mask_for_role(role)
        self.hmac_verified = hmac_verified
        self.auth_seq = UInt64(0)
        self.auth = McpSessionAuth(seed_entropy=key_seed, reject_replays=True)
        var fp = hmac_sha256_hex(self.auth.secret, "flint-agent-fp:" + session_id)
        self.key_fingerprint = String(fp[byte=0 : min(12, fp.byte_length())])
        self.peer_pid = -1
        self.secret_fd = -1

    def __init__(out self, *, copy: Self):
        self.role = copy.role
        self.session_id = copy.session_id
        self.stage_id = copy.stage_id
        self.domain_mask = copy.domain_mask
        self.hmac_verified = copy.hmac_verified
        self.auth_seq = copy.auth_seq
        self.key_fingerprint = copy.key_fingerprint
        self.auth = copy.auth.copy()
        self.peer_pid = copy.peer_pid
        self.secret_fd = copy.secret_fd

    def clone_client_signer(self) -> McpSessionAuth:
        """Creates a client-side HMAC signer sharing this session's ephemeral secret."""
        return self.auth.clone_peer()

    def sign_envelope(mut self, payload_json: String) -> String:
        """Signs `payload_json` with this session's ephemeral HMAC-SHA256 key."""
        return sign_mcp_envelope(self.auth, payload_json)

    def verify_envelope(mut self, envelope_json: String) -> Tuple[Bool, String, String]:
        """Verifies HMAC-SHA256 signature & monotonic anti-replay seq; returns `(ok, err_code, payload)`."""
        var res = verify_mcp_envelope(self.auth, envelope_json)
        if not res.ok:
            return (False, res.error_code, "")
        self.hmac_verified = True
        self.auth_seq = res.seq
        return (True, "", res.payload)


def provision_hmac_secret_fd(auth: McpSessionAuth) -> Int:
    """Creates a read-only anonymous pipe containing the session's hex HMAC-SHA256 secret
    for `FLINT_MCP_HMAC_SECRET_FD` inheritance without ever exposing the secret in argv/environ."""
    var fds: Array[Int32, 2] = [-1, -1]
    if external_call["pipe", Int32](Pointer(to=fds)) != 0:
        return -1
    comptime HEX_CHARS: String = "0123456789abcdef"
    var buf = List[UInt8](capacity=len(auth.secret) * 2 + 1)
    for bi in range(len(auth.secret)):
        var v = Int(auth.secret[bi])
        buf.append(HEX_CHARS.as_bytes()[(v >> 4) & 0xF])
        buf.append(HEX_CHARS.as_bytes()[v & 0xF])
    buf.append(UInt8(10))  # '\n'
    var written = external_call["write", Int](fds[1], buf.unsafe_ptr(), len(buf))
    _ = external_call["close", Int32](fds[1])
    if written != len(buf):
        _ = external_call["close", Int32](fds[0])
        return -1
    # Clear FD_CLOEXEC on read end so the spawned ACP child can inherit FLINT_MCP_HMAC_SECRET_FD
    _ = external_call["fcntl", Int32](fds[0], Int32(2), Int32(0))
    return Int(fds[0])


def close_hmac_secret_fd(fd: Int):
    if fd >= 0:
        _ = external_call["close", Int32](Int32(fd))


def format_mcp_servers_with_secret_fd(
    studio_exe: String,
    socket_path: String,
    secret_fd: Int,
    session_id: String,
    server_name: String = "flint-studio",
) -> String:
    """Formats `AcpClient.mcp_servers_json` passing `FLINT_MCP_HMAC_SECRET_FD` (never the raw secret)."""
    var env_json = (
        '[{"name":"FLINT_MCP_AUTH_MODE","value":"hmac-sha256"}'
        + (',{"name":"FLINT_MCP_HMAC_SECRET_FD","value":' + json_quote(String(secret_fd)) + "}" if secret_fd >= 0 else "")
        + (',{"name":"FLINT_MCP_SESSION_ID","value":' + json_quote(session_id) + "}" if session_id.byte_length() > 0 else "")
        + "]"
    )
    return (
        '[{"name":'
        + json_quote(server_name)
        + ',"command":'
        + json_quote(studio_exe)
        + ',"args":["--mcp-connect",'
        + json_quote(socket_path)
        + '],"env":'
        + env_json
        + "}]"
    )


@fieldwise_init
struct AgentAuditEntry(Copyable, Movable):
    """Immutable authenticated tool-authorization audit record for Multi-Agent Studio Theatre."""
    var seq: UInt64
    var session_id: String
    var stage_id: Int
    var role: UInt8
    var domain_mask: UInt32
    var tool_name: String
    var allowed: Bool
    var hmac_verified: Bool
    var reason: String

# Node Execution Statuses
comptime NODE_PENDING: Int = 0
comptime NODE_RUNNING: Int = 1
comptime NODE_PASSED: Int = 2
comptime NODE_FAILED: Int = 3
comptime NODE_ROLLED_BACK: Int = 4
comptime NODE_SKIPPED: Int = 5

# Typed Cross-Role Handoff Artifact Kinds
comptime ARTIFACT_SCENE_DIGEST: Int = 0
comptime ARTIFACT_MULTIVIEW_CRITIQUE: Int = 1
comptime ARTIFACT_FLRP_REPRO: Int = 2
comptime ARTIFACT_FITTED_MATERIAL: Int = 3
comptime ARTIFACT_WEB_BUILD: Int = 4


def director_node_status_label(status: Int) -> String:
    if status == NODE_RUNNING:
        return "running"
    if status == NODE_PASSED:
        return "passed"
    if status == NODE_FAILED:
        return "failed"
    if status == NODE_ROLLED_BACK:
        return "rolled_back"
    if status == NODE_SKIPPED:
        return "skipped"
    return "pending"


def director_artifact_kind_label(kind: Int) -> String:
    if kind == ARTIFACT_MULTIVIEW_CRITIQUE:
        return "multiview_critique"
    if kind == ARTIFACT_FLRP_REPRO:
        return "flrp_repro"
    if kind == ARTIFACT_FITTED_MATERIAL:
        return "fitted_material"
    if kind == ARTIFACT_WEB_BUILD:
        return "web_build"
    return "scene_digest"


@fieldwise_init
struct McpToolSpec(Copyable, Movable):
    """Single-source Studio 2 MCP tool classification entry (`#089`):
    - `name`: canonical MCP tool name.
    - `mutating`: whether a default invocation mutates scene/project/disk state (gates `MCP_GATE_MUTATING`).
    - `shared_readonly`: whether all 4 Director roles may invoke the tool as a shared inspection/verification tool."""
    var name: String
    var mutating: Bool
    var shared_readonly: Bool


def studio2_tool_specs() -> List[McpToolSpec]:
    """Single-source-of-truth specification table for every Studio 2 MCP tool (`#089`)."""
    var specs = List[McpToolSpec](capacity=36)
    # Read-only inspection / audit / analysis tools (`mutating=False`)
    specs.append(McpToolSpec("memory.read", False, True))
    specs.append(McpToolSpec("scene.diff_since", False, True))
    specs.append(McpToolSpec("director.scrub_and_capture", False, True))
    specs.append(McpToolSpec("profiler.capture_frame_breakdown", False, True))
    specs.append(McpToolSpec("brush.get_ai_region", False, True))
    specs.append(McpToolSpec("brush.csg_audit", False, True))
    specs.append(McpToolSpec("brush.csg_export_recipe", False, True))
    specs.append(McpToolSpec("ide.open", False, True))
    specs.append(McpToolSpec("audio.inspect_spectrum_lufs", False, True))
    specs.append(McpToolSpec("studio.inspect_graph", False, True))
    specs.append(McpToolSpec("assets.semantic_search", False, True))
    specs.append(McpToolSpec("render.certify_asset", False, True))
    specs.append(McpToolSpec("scan.get_state", False, True))
    specs.append(McpToolSpec("scan.pick_point", False, True))
    specs.append(McpToolSpec("scan.capture_view", False, True))
    specs.append(McpToolSpec("scan.evaluate_fit", False, True))
    specs.append(McpToolSpec("arch.verify_requirements", False, True))
    specs.append(McpToolSpec("arch.bom_takeoff", False, True))
    specs.append(McpToolSpec("arch.axon_sheet", False, True))
    specs.append(McpToolSpec("char.audit_glb", False, True))
    specs.append(McpToolSpec("char.fit_capsules", False, True))
    specs.append(McpToolSpec("motion.eval_ease", False, True))
    specs.append(McpToolSpec("motion.path_morph", False, True))
    # Mutating Studio 2 tools (`mutating=True`)
    specs.append(McpToolSpec("memory.write", True, False))
    specs.append(McpToolSpec("director.plan", True, False))
    specs.append(McpToolSpec("director.step", True, False))
    specs.append(McpToolSpec("director.render_sequence", True, True))
    specs.append(McpToolSpec("studio.gate_define", True, False))
    specs.append(McpToolSpec("studio.ratchet_verify", True, True))
    specs.append(McpToolSpec("brush.configure_and_stroke", True, False))
    specs.append(McpToolSpec("brush.csg_import_map", True, False))
    specs.append(McpToolSpec("studio.generate_kimodo_motion", True, False))
    specs.append(McpToolSpec("world.build_recipe", True, False))
    specs.append(McpToolSpec("world.erode_terrain", True, False))
    specs.append(McpToolSpec("world.generate_wfc", True, False))
    specs.append(McpToolSpec("gameplay.configure_entity", True, False))
    specs.append(McpToolSpec("physics.make_destructible", True, False))
    specs.append(McpToolSpec("audio.configure_spatial", True, False))
    specs.append(McpToolSpec("audio.eval_cycles_pattern", True, False))
    specs.append(McpToolSpec("flook.set_wipe", True, False))
    specs.append(McpToolSpec("gym.control", True, False))
    specs.append(McpToolSpec("assets.process_mesh", True, False))
    specs.append(McpToolSpec("render.unrender_fit", True, False))
    specs.append(McpToolSpec("cad.import_step", True, False))
    specs.append(McpToolSpec("cad.assembly_step", True, False))
    specs.append(McpToolSpec("cad.cad_to_dxf_ortho", True, False))
    specs.append(McpToolSpec("scan.load", True, False))
    specs.append(McpToolSpec("scan.drone_move", True, False))
    specs.append(McpToolSpec("scan.measure", True, False))
    specs.append(McpToolSpec("scan.mark_region", True, False))
    specs.append(McpToolSpec("scan.fit_primitive", True, False))
    specs.append(McpToolSpec("scan.add_cad_solid", True, False))
    specs.append(McpToolSpec("scan.export_cad", True, False))
    specs.append(McpToolSpec("scan.sync_to_scene", True, False))
    specs.append(McpToolSpec("arch.zoning_envelope", True, False))
    specs.append(McpToolSpec("arch.space_program", True, False))
    specs.append(McpToolSpec("arch.sync_to_scene", True, False))
    specs.append(McpToolSpec("char.groom_bind", True, False))
    specs.append(McpToolSpec("char.groom_sim", True, False))
    specs.append(McpToolSpec("char.wardrobe_conform", True, False))
    specs.append(McpToolSpec("motion.timeline_bake", True, False))
    specs.append(McpToolSpec("motion.stagger_entities", True, False))
    return specs^


def lookup_studio2_tool_spec(tool_name: String) -> Tuple[Bool, McpToolSpec]:
    """Looks up `tool_name` in the single-source `studio2_tool_specs()` table (`#089`)."""
    var specs = studio2_tool_specs()
    for i in range(len(specs)):
        if specs[i].name == tool_name:
            return (True, specs[i].copy())
    return (False, McpToolSpec("", True, False))


def studio2_tool_is_mutating(tool_name: String) -> Bool:
    """Returns whether a Studio 2 tool is mutating from the single-source `McpToolSpec` table (`#089`).
    Returns False for known read-only Studio 2 inspection tools and True for mutating Studio 2 tools."""
    var found = lookup_studio2_tool_spec(tool_name)
    if found[0]:
        return found[1].mutating
    return False


def studio2_tool_is_shared_readonly(tool_name: String) -> Bool:
    """Returns True if `tool_name` is a Studio 2 tool allowed across all Director roles (`#089`)."""
    var found = lookup_studio2_tool_spec(tool_name)
    if found[0]:
        return found[1].shared_readonly
    return False


def studio_mcp_tool_is_mutating(tool_name: String) -> Bool:
    """Unified single-source mutation classifier for Studio MCP v2 (`#089`):
    checks the Studio 2 `McpToolSpec` table first so read-only Studio 2 inspection tools NEVER
    fall through to fail-closed `mcp_tool_is_mutating(tool_name)`."""
    var found = lookup_studio2_tool_spec(tool_name)
    if found[0]:
        return found[1].mutating
    return mcp_tool_is_mutating(tool_name)


def _is_shared_readonly_tool(tool_name: String) -> Bool:
    if studio2_tool_is_shared_readonly(tool_name):
        return True
    return (
        tool_name == "ecs.query_entities"
        or tool_name == "ecs.inspect_components"
        or tool_name == "scene.inspect_semantic"
        or tool_name == "render.capture_viewport"
        or tool_name == "render.capture_multiview"
        or tool_name == "render.inspect_gpu_frame"
        or tool_name == "tweaks.list"
        or tool_name == "asset.list"
        or tool_name == "code.diagnostics"
        or tool_name == "code.build_status"
        or tool_name == "physics.raycast_query"
        or tool_name == "physics.trigger_events"
        or tool_name == "nav.query_path"
        or tool_name == "mesh.analyze_and_repair"
        or tool_name == "mesh.benchmark_compare"
        or tool_name == "studio.render_programmatic_video"
        or tool_name == "studio.render_product_reel"
        or tool_name == "anim.inspect_rig"
        or tool_name == "anim.list_sockets"
        or tool_name == "anim.job_status"
        or tool_name == "gen.job_status"
    )


def role_allows_mcp_tool(role: UInt8, tool_name: String, mode: String = "", kind: String = "", field: String = "") -> Bool:
    """Enforces per-role MCP tool capability allowlists across all 4 specialist roles."""
    if tool_name == "asset.revise_motion":
        return mode == "read" or role == ROLE_SCENE_BUILDER
    if tool_name == "procedural.eval_sdf":
        if mode == "read" or mode == "source":
            return True
        if role == ROLE_LOOKDEV_ARTIST and (mode == "preview_patch" or mode == "apply_patch"):
            return ((kind == "material" and (field == "color_linear" or field == "metallic" or field == "roughness"))
                    or (kind == "part" and (field == "material" or field == "uv_scale" or field == "uv_offset")))
    if _is_shared_readonly_tool(tool_name):
        return True
    if tool_name == "memory.write" or tool_name == "director.plan" or tool_name == "director.step":
        return True

    if role == ROLE_SCENE_BUILDER:
        return (
            tool_name == "ecs.spawn_entity"
            or tool_name == "ecs.patch_components"
            or tool_name == "ecs.despawn_entity"
            or tool_name == "entity.set_transform"
            or tool_name == "scene.set_entity_enabled"
            or tool_name == "scene.solve_layout"
            or tool_name == "scene.batch_apply"
            or tool_name == "scene.save"
            or tool_name == "scene.load"
            or tool_name == "procedural.generate_asset"
            or tool_name == "procedural.create_mesh"
            or tool_name == "procedural.eval_sdf"
            or tool_name == "procedural.biome_scatter"
            or tool_name == "world.build_recipe"
            or tool_name == "world.erode_terrain"
            or tool_name == "world.generate_wfc"
            or tool_name == "prefab.spawn"
            or tool_name == "nav.bake"
            or tool_name == "brush.configure_and_stroke"
            or tool_name == "brush.csg_import_map"
            or tool_name == "scene.import_sfm_poses"
            or tool_name == "studio.generate_kimodo_motion"
            or tool_name == "anim.auto_rig"
            or tool_name == "anim.move_joint"
            or tool_name == "anim.rotate_joint"
            or tool_name == "anim.edit_weights"
            or tool_name == "anim.retarget_clip"
            or tool_name == "anim.preview_clip"
            or tool_name == "anim.attach_prop"
            or tool_name == "anim.rig_pipe_eval"
            or tool_name == "gen.character"
            or tool_name == "gen.cancel"
            or tool_name == "studio.undo_redo"
            or tool_name == "studio.gate_define"
            or tool_name.startswith("scan.")
            or tool_name.startswith("arch.")
            or tool_name.startswith("char.")
            or tool_name.startswith("motion.")
        )

    if role == ROLE_LOOKDEV_ARTIST:
        return (
            tool_name == "scene.set_mood"
            or tool_name == "render.set_atmosphere"
            or tool_name == "render.configure_npr_cel"
            or tool_name == "render.trigger_post_fx"
            or tool_name == "render.set_stylized_post"
            or tool_name == "render.capture_turntable_gif"
            or tool_name == "shader.compile_and_hotswap"
            or tool_name == "material.assign"
            or tool_name == "material.create_procedural"
            or tool_name == "studio.fit_material_from_image"
            or tool_name == "audio.configure_spatial"
            or tool_name == "light.spawn"
            or tool_name == "camera.set_view"
            or tool_name == "tweaks.set"
            or tool_name == "anim.auto_rig"
            or tool_name == "anim.edit_weights"
            or tool_name == "anim.preview_clip"
            or tool_name == "anim.attach_prop"
            or tool_name == "anim.rig_pipe_eval"
            or tool_name == "gen.character"
            or tool_name == "gen.cancel"
            or tool_name == "studio.publish_web"
            or tool_name == "studio.undo_redo"
            or tool_name == "studio.gate_define"
            or tool_name.startswith("scan.")
            or tool_name.startswith("arch.")
            or tool_name.startswith("char.")
            or tool_name.startswith("motion.")
        )

    if role == ROLE_GAMEPLAY_CODER:
        return (
            tool_name == "code.build_hot_reload"
            or tool_name == "ide.open"
            or tool_name == "physics.step_deterministic"
            or tool_name == "physics.make_destructible"
            or tool_name == "gameplay.configure_entity"
            or tool_name == "audio.configure_spatial"
            or tool_name == "anim.set_state"
            or tool_name == "anim.retarget_clip"
            or tool_name == "anim.preview_clip"
            or tool_name == "anim.attach_prop"
            or tool_name == "anim.rig_pipe_eval"
            or tool_name == "audio.play"
            or tool_name == "tweaks.set"
            or tool_name == "studio.pie_control"
            or tool_name == "pie.inject_input"
            or tool_name == "pie.run_playtest"
            or tool_name == "studio.preview_neural_transition"
            or tool_name == "ecs.patch_components"
            or tool_name == "studio.undo_redo"
            or tool_name == "studio.gate_define"
            or tool_name.startswith("scan.")
            or tool_name.startswith("arch.")
            or tool_name.startswith("char.")
            or tool_name.startswith("motion.")
        )

    if role == ROLE_QA_PLAYTESTER:
        # Strictly read-only + PIE execution + diagnostics (never mutates authoring scene/code!)
        return (
            tool_name == "studio.pie_control"
            or tool_name == "pie.inject_input"
            or tool_name == "pie.run_playtest"
            or tool_name == "physics.step_deterministic"
            or tool_name == "render.capture_turntable_gif"
            or tool_name == "studio.gate_define"
        )

    return False


struct DirectorArtifact(Copyable, Movable):
    """Typed artifact handed off between producer and consumer stages in the Director DAG."""
    var kind: Int
    var producer_stage: Int
    var consumer_stage: Int
    var summary: String
    var payload_json: String
    var state_hash: UInt64
    var web_preview_source: String

    def __init__(
        out self,
        kind: Int = ARTIFACT_SCENE_DIGEST,
        producer_stage: Int = DIRECTOR_STAGE_LAYOUT,
        consumer_stage: Int = DIRECTOR_STAGE_LOOKDEV,
        summary: String = "",
        payload_json: String = "{}",
        state_hash: UInt64 = 0,
        web_preview_source: String = "",
    ):
        self.kind = kind
        self.producer_stage = producer_stage
        self.consumer_stage = consumer_stage
        self.summary = summary
        self.payload_json = payload_json
        self.state_hash = state_hash
        self.web_preview_source = web_preview_source

    def to_json(self) -> String:
        return (
            '{"kind":'
            + json_quote(director_artifact_kind_label(self.kind))
            + ',"producer_stage":'
            + String(self.producer_stage)
            + ',"consumer_stage":'
            + String(self.consumer_stage)
            + ',"summary":'
            + json_quote(self.summary)
            + ',"state_hash":'
            + json_quote(String(self.state_hash))
            + ',"web_preview_source":'
            + json_quote(self.web_preview_source)
            + ',"payload":'
            + (self.payload_json if self.payload_json.byte_length() > 0 else "{}")
            + "}"
        )


struct DirectorNode(Copyable, Movable):
    """Single stage in the checkpointed Multi-Role ACP Director DAG."""
    var stage_id: Int
    var name: String
    var role: UInt8
    var prompt_template: String
    var depends_on: List[Int]
    var max_turns: Int
    var turns_used: Int
    var max_retries: Int
    var retries_used: Int
    var retry_target_stage: Int
    var status: Int
    var checkpoint_tx_id: UInt64
    var checkpoint_step_id: Int
    var require_critic_gate: Bool
    var session_id: String
    var domain_mask: UInt32
    var last_error: String
    var last_remediations: List[String]
    var last_offending_editor_ids: List[UInt64]

    def __init__(
        out self,
        stage_id: Int,
        name: String,
        role: UInt8,
        prompt_template: String,
        max_turns: Int = 6,
        max_retries: Int = 2,
        retry_target_stage: Int = -1,
        require_critic_gate: Bool = True,
        domain_mask: UInt32 = AGENT_DOMAIN_NONE,
    ):
        self.stage_id = stage_id
        self.name = name
        self.role = role
        self.prompt_template = prompt_template
        self.depends_on = List[Int]()
        self.max_turns = max(1, max_turns)
        self.turns_used = 0
        self.max_retries = max(0, max_retries)
        self.retries_used = 0
        self.retry_target_stage = retry_target_stage
        self.status = NODE_PENDING
        self.checkpoint_tx_id = UInt64(0)
        self.checkpoint_step_id = -1
        self.require_critic_gate = require_critic_gate
        self.session_id = ""
        self.domain_mask = domain_mask if domain_mask != AGENT_DOMAIN_NONE else default_domain_mask_for_role(role)
        self.last_error = ""
        self.last_remediations = List[String]()
        self.last_offending_editor_ids = List[UInt64]()

    def __init__(out self, *, copy: Self):
        self.stage_id = copy.stage_id
        self.name = copy.name
        self.role = copy.role
        self.prompt_template = copy.prompt_template
        self.depends_on = copy.depends_on.copy()
        self.max_turns = copy.max_turns
        self.turns_used = copy.turns_used
        self.max_retries = copy.max_retries
        self.retries_used = copy.retries_used
        self.retry_target_stage = copy.retry_target_stage
        self.status = copy.status
        self.checkpoint_tx_id = copy.checkpoint_tx_id
        self.checkpoint_step_id = copy.checkpoint_step_id
        self.require_critic_gate = copy.require_critic_gate
        self.session_id = copy.session_id
        self.domain_mask = copy.domain_mask
        self.last_error = copy.last_error
        self.last_remediations = copy.last_remediations.copy()
        self.last_offending_editor_ids = copy.last_offending_editor_ids.copy()

    def to_json(self) -> String:
        var deps = String("[")
        for i in range(len(self.depends_on)):
            if i > 0:
                deps += ","
            deps += String(self.depends_on[i])
        deps += "]"
        return (
            '{"stage_id":'
            + String(self.stage_id)
            + ',"name":'
            + json_quote(self.name)
            + ',"role":'
            + json_quote(agent_role_short_tag(self.role))
            + ',"status":'
            + json_quote(director_node_status_label(self.status))
            + ',"depends_on":'
            + deps
            + ',"turns_used":'
            + String(self.turns_used)
            + ',"max_turns":'
            + String(self.max_turns)
            + ',"retries_used":'
            + String(self.retries_used)
            + ',"max_retries":'
            + String(self.max_retries)
            + ',"retry_target_stage":'
            + String(self.retry_target_stage)
            + ',"checkpoint_tx_id":'
            + String(self.checkpoint_tx_id)
            + ',"checkpoint_step_id":'
            + String(self.checkpoint_step_id)
            + ',"require_critic_gate":'
            + ("true" if self.require_critic_gate else "false")
            + ',"session_id":'
            + json_quote(self.session_id)
            + ',"last_error":'
            + json_quote(self.last_error)
            + "}"
        )


struct DirectorGraph(Copyable, Movable, Resource):
    """Checkpointed 4-stage Multi-Role ACP Director DAG (`Layout -> LookDev -> Gameplay -> QA`)."""
    comptime RESOURCE_ID: UInt64 = UInt64(0x464C545F44495232)

    var workflow_name: String
    var goal_prompt: String
    var nodes: List[DirectorNode]
    var artifacts: List[DirectorArtifact]
    var active_stage: Int
    var halted: Bool
    var halt_reason: String
    var require_workspace_trust: Bool
    var workspace_trusted: Bool
    var total_turn_budget: Int
    var total_turns_used: Int
    var require_hmac_auth: Bool
    var sessions: List[AgentSessionIdentity]
    var audit_log: List[AgentAuditEntry]
    var next_audit_seq: UInt64

    def __init__(out self, workflow_name: String = "brief_to_playable", goal_prompt: String = ""):
        self.workflow_name = workflow_name
        self.goal_prompt = goal_prompt
        self.nodes = List[DirectorNode]()
        self.artifacts = List[DirectorArtifact]()
        self.active_stage = -1
        self.halted = False
        self.halt_reason = ""
        self.require_workspace_trust = True
        self.workspace_trusted = False
        self.total_turn_budget = 24
        self.total_turns_used = 0
        self.require_hmac_auth = False
        self.sessions = List[AgentSessionIdentity]()
        self.audit_log = List[AgentAuditEntry]()
        self.next_audit_seq = UInt64(1)

    def __init__(out self, *, copy: Self):
        self.workflow_name = copy.workflow_name
        self.goal_prompt = copy.goal_prompt
        self.nodes = copy.nodes.copy()
        self.artifacts = copy.artifacts.copy()
        self.active_stage = copy.active_stage
        self.halted = copy.halted
        self.halt_reason = copy.halt_reason
        self.require_workspace_trust = copy.require_workspace_trust
        self.workspace_trusted = copy.workspace_trusted
        self.total_turn_budget = copy.total_turn_budget
        self.total_turns_used = copy.total_turns_used
        self.require_hmac_auth = copy.require_hmac_auth
        self.sessions = copy.sessions.copy()
        self.audit_log = copy.audit_log.copy()
        self.next_audit_seq = copy.next_audit_seq

    @staticmethod
    def brief_to_playable(goal: String, workspace_trusted: Bool = False) -> DirectorGraph:
        """Canonical 4-stage DAG: `Layout -> LookDev -> Gameplay -> QA Playtest`."""
        var g = DirectorGraph("brief_to_playable", goal)
        g.workspace_trusted = workspace_trusted
        g.total_turn_budget = 24

        var n0 = DirectorNode(
            DIRECTOR_STAGE_LAYOUT,
            "Layout",
            ROLE_SCENE_BUILDER,
            "Build grounded SDF/biome/prefab layout for: " + goal,
            max_turns=6,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_LAYOUT,
        )
        var n1 = DirectorNode(
            DIRECTOR_STAGE_LOOKDEV,
            "LookDev",
            ROLE_LOOKDEV_ARTIST,
            "Dial mood, lighting, PBR materials, LUTs & verify 4-view FLIP for: " + goal,
            max_turns=6,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_LOOKDEV,
        )
        n1.depends_on.append(DIRECTOR_STAGE_LAYOUT)

        var n2 = DirectorNode(
            DIRECTOR_STAGE_GAMEPLAY,
            "Gameplay",
            ROLE_GAMEPLAY_CODER,
            "Wire interactive Mojo gameplay, physics, audio & hot-reload for: " + goal,
            max_turns=8,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_GAMEPLAY,
        )
        n2.depends_on.append(DIRECTOR_STAGE_LOOKDEV)

        var n3 = DirectorNode(
            DIRECTOR_STAGE_QA_PLAYTEST,
            "QA Playtest",
            ROLE_QA_PLAYTESTER,
            "Run 100x PIE invariant sweep & emit .flrp repro on failure for: " + goal,
            max_turns=4,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_GAMEPLAY,
        )
        n3.depends_on.append(DIRECTOR_STAGE_GAMEPLAY)

        g.nodes.append(n0^)
        g.nodes.append(n1^)
        g.nodes.append(n2^)
        g.nodes.append(n3^)
        return g^

    @staticmethod
    def photo_to_lookdev(photo_path: String, goal: String, workspace_trusted: Bool = False) -> DirectorGraph:
        """3-stage inverse-rendering lookdev DAG (`Layout -> LookDev -> QA Playtest`)."""
        var g = DirectorGraph("photo_to_lookdev", goal)
        g.workspace_trusted = workspace_trusted
        g.total_turn_budget = 16

        var n0 = DirectorNode(
            DIRECTOR_STAGE_LAYOUT,
            "Layout",
            ROLE_SCENE_BUILDER,
            "Stage hero showcase geometry for reference: " + photo_path,
            max_turns=4,
            max_retries=1,
            retry_target_stage=DIRECTOR_STAGE_LAYOUT,
        )
        var n1 = DirectorNode(
            DIRECTOR_STAGE_LOOKDEV,
            "LookDev",
            ROLE_LOOKDEV_ARTIST,
            "Fit PBR recipe from " + photo_path + " and iterate FLIP ratchet: " + goal,
            max_turns=8,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_LOOKDEV,
        )
        n1.depends_on.append(DIRECTOR_STAGE_LAYOUT)

        var n2 = DirectorNode(
            DIRECTOR_STAGE_QA_PLAYTEST,
            "QA Playtest",
            ROLE_QA_PLAYTESTER,
            "Verify visual exposure, framing & zero spatial defects against " + photo_path,
            max_turns=4,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_LOOKDEV,
        )
        n2.depends_on.append(DIRECTOR_STAGE_LOOKDEV)

        g.nodes.append(n0^)
        g.nodes.append(n1^)
        g.nodes.append(n2^)
        return g^

    @staticmethod
    def autonomous_bug_hunt(goal: String, workspace_trusted: Bool = False) -> DirectorGraph:
        """2-stage QA-driven bug-hunt loop (`QA Playtest <-> Gameplay`)."""
        var g = DirectorGraph("autonomous_bug_hunt", goal)
        g.workspace_trusted = workspace_trusted
        g.total_turn_budget = 16

        var n0 = DirectorNode(
            DIRECTOR_STAGE_QA_PLAYTEST,
            "QA Playtest",
            ROLE_QA_PLAYTESTER,
            "Hunt PIE invariant failures & capture .flrp repro: " + goal,
            max_turns=4,
            max_retries=1,
            retry_target_stage=DIRECTOR_STAGE_QA_PLAYTEST,
            require_critic_gate=False,
        )
        var n1 = DirectorNode(
            DIRECTOR_STAGE_GAMEPLAY,
            "Gameplay",
            ROLE_GAMEPLAY_CODER,
            "Fix .flrp repro failure & re-verify: " + goal,
            max_turns=8,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_GAMEPLAY,
        )
        n1.depends_on.append(DIRECTOR_STAGE_QA_PLAYTEST)

        g.nodes.append(n0^)
        g.nodes.append(n1^)
        return g^

    @staticmethod
    def concurrent_studio_pipeline(goal: String, workspace_trusted: Bool = False) -> DirectorGraph:
        """Concurrent multi-domain DAG: `Layout (SCENE)` -> parallel `[LookDev (LIGHTING) | Audio (AUDIO) | Gameplay (CODE)]` -> `QA Playtest (QA)`."""
        var g = DirectorGraph("concurrent_studio_pipeline", goal)
        g.workspace_trusted = workspace_trusted
        g.total_turn_budget = 32
        g.require_hmac_auth = True

        var n_layout = DirectorNode(
            DIRECTOR_STAGE_LAYOUT,
            "Layout",
            ROLE_SCENE_BUILDER,
            "Build grounded scene layout for: " + goal,
            max_turns=6,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_LAYOUT,
            domain_mask=AGENT_DOMAIN_SCENE,
        )
        var n_lookdev = DirectorNode(
            DIRECTOR_STAGE_LOOKDEV,
            "LookDev",
            ROLE_LOOKDEV_ARTIST,
            "Dial lighting, PBR materials & post-FX for: " + goal,
            max_turns=6,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_LOOKDEV,
            domain_mask=AGENT_DOMAIN_LIGHTING,
        )
        n_lookdev.depends_on.append(DIRECTOR_STAGE_LAYOUT)

        var n_audio = DirectorNode(
            DIRECTOR_STAGE_AUDIO,
            "Audio",
            ROLE_SCENE_BUILDER,
            "Author acoustic zones, foley & ambient synth for: " + goal,
            max_turns=4,
            max_retries=2,
            retry_target_stage=DIRECTOR_STAGE_AUDIO,
            domain_mask=AGENT_DOMAIN_AUDIO,
        )
        n_audio.depends_on.append(DIRECTOR_STAGE_LAYOUT)

        var n_code = DirectorNode(
            DIRECTOR_STAGE_GAMEPLAY,
            "Gameplay",
            ROLE_GAMEPLAY_CODER,
            "Implement Mojo gameplay scripts & hot-reload for: " + goal,
            max_turns=8,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_GAMEPLAY,
            domain_mask=AGENT_DOMAIN_CODE,
        )
        n_code.depends_on.append(DIRECTOR_STAGE_LAYOUT)

        var n_qa = DirectorNode(
            DIRECTOR_STAGE_QA_PLAYTEST,
            "QA Playtest",
            ROLE_QA_PLAYTESTER,
            "Verify PIE invariants & capture .flrp repro for: " + goal,
            max_turns=4,
            max_retries=3,
            retry_target_stage=DIRECTOR_STAGE_GAMEPLAY,
            domain_mask=AGENT_DOMAIN_QA,
        )
        n_qa.depends_on.append(DIRECTOR_STAGE_LOOKDEV)
        n_qa.depends_on.append(DIRECTOR_STAGE_AUDIO)
        n_qa.depends_on.append(DIRECTOR_STAGE_GAMEPLAY)

        g.nodes.append(n_layout^)
        g.nodes.append(n_lookdev^)
        g.nodes.append(n_audio^)
        g.nodes.append(n_code^)
        g.nodes.append(n_qa^)
        return g^

    def _find_node(self, stage_id: Int) -> Int:
        for i in range(len(self.nodes)):
            if self.nodes[i].stage_id == stage_id:
                return i
        return -1

    def locked_domain_mask(self) -> UInt32:
        """Bitwise OR of all resource domains currently locked by running stages."""
        var mask: UInt32 = AGENT_DOMAIN_NONE
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_RUNNING:
                mask |= self.nodes[i].domain_mask
        return mask

    def running_stages(self) -> List[Int]:
        """Returns all concurrently running `stage_id`s."""
        var out = List[Int]()
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_RUNNING:
                out.append(self.nodes[i].stage_id)
        return out^

    def ready_stages(self) -> List[Int]:
        """Returns all pending `stage_id`s whose dependencies passed and whose domain locks are free."""
        var out = List[Int]()
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_PENDING:
                var sid = self.nodes[i].stage_id
                if self.can_start_stage(sid)[0]:
                    out.append(sid)
        return out^

    def can_start_stage(self, stage_id: Int) -> Tuple[Bool, String]:
        """Validates workspace trust, budgets, DAG dependencies, and per-stage resource-domain locks."""
        if self.halted:
            return (False, "director halted: " + self.halt_reason)
        if self.require_workspace_trust and not self.workspace_trusted:
            return (False, "workspace agent trust required before running autonomous Director DAG")
        if self.total_turns_used >= self.total_turn_budget:
            return (False, "global turn budget exhausted (" + String(self.total_turn_budget) + ")")
        var ni = self._find_node(stage_id)
        if ni < 0:
            return (False, "unknown stage_id: " + String(stage_id))
        ref node = self.nodes[ni]
        if node.status == NODE_RUNNING:
            return (False, "stage " + node.name + " is already running")
        if node.turns_used >= node.max_turns:
            return (False, "stage turn budget exhausted for " + node.name)
        for di in range(len(node.depends_on)):
            var dep_idx = self._find_node(node.depends_on[di])
            if dep_idx < 0 or self.nodes[dep_idx].status != NODE_PASSED:
                return (
                    False,
                    "stage " + node.name + " blocked on unpassed dependency stage " + String(node.depends_on[di]),
                )
        # Per-stage resource-domain lock check (allows disjoint domains to run concurrently!)
        for ri in range(len(self.nodes)):
            if ri != ni and self.nodes[ri].status == NODE_RUNNING:
                var overlap = self.nodes[ri].domain_mask & node.domain_mask
                if overlap != AGENT_DOMAIN_NONE:
                    return (
                        False,
                        "resource-domain lock conflict ("
                        + agent_domain_names(overlap)
                        + ") with running stage "
                        + self.nodes[ri].name,
                    )
        return (True, "ok")

    def _upsert_session(mut self, var ident: AgentSessionIdentity):
        for i in range(len(self.sessions)):
            if self.sessions[i].session_id == ident.session_id:
                self.sessions[i] = ident^
                return
        self.sessions.append(ident^)

    def find_session_index(self, session_id: String) -> Int:
        for i in range(len(self.sessions)):
            if self.sessions[i].session_id == session_id:
                return i
        return -1

    def begin_stage_authenticated(
        mut self,
        stage_id: Int,
        checkpoint_tx_id: UInt64,
        checkpoint_step_id: Int = 0,
        session_id: String = "",
        key_seed: UInt64 = 0,
    ) -> Tuple[Bool, String, AgentSessionIdentity]:
        """Starts a stage under its per-stage resource-domain lock and issues a cryptographic
        `AgentSessionIdentity` bound to `(stage_id, role, domain_mask)`."""
        var chk = self.can_start_stage(stage_id)
        if not chk[0]:
            return (False, chk[1], AgentSessionIdentity())
        if checkpoint_tx_id == UInt64(0):
            return (False, "stage start requires non-zero EditorTransaction checkpoint_tx_id", AgentSessionIdentity())
        var ni = self._find_node(stage_id)
        self.nodes[ni].status = NODE_RUNNING
        self.nodes[ni].checkpoint_tx_id = checkpoint_tx_id
        self.nodes[ni].checkpoint_step_id = checkpoint_step_id
        var sid = (
            session_id
            if session_id.byte_length() > 0
            else ("acp_" + agent_role_short_tag(self.nodes[ni].role) + "_s" + String(stage_id))
        )
        self.nodes[ni].session_id = sid
        self.nodes[ni].last_error = ""
        self.active_stage = stage_id
        var ident = AgentSessionIdentity(
            self.nodes[ni].role,
            sid,
            stage_id,
            self.nodes[ni].domain_mask,
            False,
            key_seed,
        )
        self._upsert_session(ident.copy())
        return (True, sid, ident^)

    def bind_session_peer_pid(mut self, session_id: String, pid: Int, secret_fd: Int = -1) -> Bool:
        """Binds the spawned `acp_pool[idx]` process PID (for `SO_PEERCRED` matching) and optional secret FD."""
        var si = self.find_session_index(session_id)
        if si < 0:
            return False
        self.sessions[si].peer_pid = pid
        if secret_fd >= 0:
            self.sessions[si].secret_fd = secret_fd
        return True

    def find_session_by_pid(self, peer_pid: Int) -> Int:
        """Matches a `SO_PEERCRED` socket peer PID against bound stage sessions (direct or descendant PID)."""
        if peer_pid <= 0:
            return -1
        for i in range(len(self.sessions)):
            var spid = self.sessions[i].peer_pid
            if spid > 0 and (peer_pid == spid or pid_is_descendant_of(peer_pid, spid)):
                return i
        return -1

    def begin_stage(
        mut self,
        stage_id: Int,
        checkpoint_tx_id: UInt64,
        checkpoint_step_id: Int = 0,
        session_id: String = "",
    ) -> Tuple[Bool, String]:
        """Starts a stage, acquires its domain lock, issues a session identity, and records checkpoint."""
        var res = self.begin_stage_authenticated(stage_id, checkpoint_tx_id, checkpoint_step_id, session_id)
        return (res[0], res[1])

    def authorize_session_tool(
        mut self,
        session_id: String,
        tool_name: String,
        signed_envelope: String = "",
        mode: String = "",
        kind: String = "",
        field: String = "",
    ) -> Tuple[Bool, String]:
        """Authenticates & authorizes a tool call against its per-session `AgentSessionIdentity`
        (HMAC-SHA256 + anti-replay + role capability allowlist + domain lock) and appends an
        immutable `AgentAuditEntry`."""
        var seq = self.next_audit_seq
        self.next_audit_seq += 1
        var si = self.find_session_index(session_id)
        if si < 0:
            self.audit_log.append(
                AgentAuditEntry(seq, session_id, -1, ROLE_SCENE_BUILDER, AGENT_DOMAIN_NONE, tool_name, False, False, "unknown session_id")
            )
            return (False, "unknown session_id: " + session_id)

        var stage_id = self.sessions[si].stage_id
        var role = self.sessions[si].role
        var dmask = self.sessions[si].domain_mask
        var ni = self._find_node(stage_id)
        if ni < 0 or self.nodes[ni].status != NODE_RUNNING:
            self.audit_log.append(
                AgentAuditEntry(seq, session_id, stage_id, role, dmask, tool_name, False, self.sessions[si].hmac_verified, "stage not running")
            )
            return (False, "session stage is not running")

        var verified = self.sessions[si].hmac_verified
        if signed_envelope.byte_length() > 0 or self.require_hmac_auth:
            if signed_envelope.byte_length() == 0:
                self.audit_log.append(
                    AgentAuditEntry(seq, session_id, stage_id, role, dmask, tool_name, False, False, "missing HMAC-SHA256 envelope")
                )
                return (False, "missing HMAC-SHA256 signed envelope")
            var vres = self.sessions[si].verify_envelope(signed_envelope)
            if not vres[0]:
                self.audit_log.append(
                    AgentAuditEntry(seq, session_id, stage_id, role, dmask, tool_name, False, False, "auth failed: " + vres[1])
                )
                return (False, "HMAC verification failed: " + vres[1])
            verified = True

        var chk = self.check_tool_allowed(stage_id, tool_name, mode, kind, field)
        self.audit_log.append(
            AgentAuditEntry(seq, session_id, stage_id, role, dmask, tool_name, chk[0], verified, chk[1])
        )
        return chk

    def check_tool_allowed(self, stage_id: Int, tool_name: String, mode: String = "", kind: String = "", field: String = "") -> Tuple[Bool, String]:
        """Checks whether `tool_name` is permitted by the stage's role allowlist and budgets."""
        if self.halted:
            return (False, "director halted: " + self.halt_reason)
        var ni = self._find_node(stage_id)
        if ni < 0:
            return (False, "unknown stage_id: " + String(stage_id))
        ref node = self.nodes[ni]
        if node.turns_used >= node.max_turns or self.total_turns_used >= self.total_turn_budget:
            return (False, "turn budget exhausted for stage " + node.name)
        if not role_allows_mcp_tool(node.role, tool_name, mode, kind, field):
            return (
                False,
                "role "
                + agent_role_short_tag(node.role)
                + " is not allowed to call MCP tool '"
                + tool_name
                + "'",
            )
        return (True, "allowed")

    def record_turn(mut self, stage_id: Int) -> Tuple[Bool, String]:
        """Consumes one turn from stage and global budgets; halts cleanly if exhausted."""
        var ni = self._find_node(stage_id)
        if ni < 0:
            return (False, "unknown stage_id")
        if self.total_turns_used >= self.total_turn_budget:
            self.halted = True
            self.halt_reason = "global turn budget exhausted"
            return (False, self.halt_reason)
        if self.nodes[ni].turns_used >= self.nodes[ni].max_turns:
            self.nodes[ni].status = NODE_FAILED
            self.nodes[ni].last_error = "stage turn budget exhausted"
            self.halted = True
            self.halt_reason = self.nodes[ni].name + " turn budget exhausted"
            return (False, self.halt_reason)
        self.nodes[ni].turns_used += 1
        self.total_turns_used += 1
        return (True, "ok")

    def next_ready_stage(self) -> Int:
        """Returns the next pending stage whose DAG dependencies have all passed, or `-1`."""
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_PENDING:
                var sid = self.nodes[i].stage_id
                if self.can_start_stage(sid)[0]:
                    return sid
        return -1

    def active_running_stage(self) -> Int:
        """Returns the `stage_id` of the currently `NODE_RUNNING` stage, or `-1` if none."""
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_RUNNING:
                return self.nodes[i].stage_id
        return -1

    def stage_role(self, stage_id: Int) -> UInt8:
        var ni = self._find_node(stage_id)
        if ni < 0:
            return ROLE_SCENE_BUILDER
        return self.nodes[ni].role

    def stage_checkpoint(self, stage_id: Int) -> Tuple[UInt64, Int]:
        """Returns `(checkpoint_tx_id, checkpoint_step_id)` for multi-step rollback."""
        var ni = self._find_node(stage_id)
        if ni < 0:
            return (UInt64(0), -1)
        return (self.nodes[ni].checkpoint_tx_id, self.nodes[ni].checkpoint_step_id)

    def stage_prompt(self, stage_id: Int) -> String:
        """Builds the live ACP prompt for `stage_id` including prior stage artifacts & retry notes."""
        var ni = self._find_node(stage_id)
        if ni < 0:
            return self.goal_prompt
        ref node = self.nodes[ni]
        var out = (
            "[Director Stage "
            + String(node.stage_id)
            + ": "
            + node.name
            + " | Role: "
            + agent_role_short_tag(node.role)
            + " | Turn Budget: "
            + String(node.turns_used)
            + "/"
            + String(node.max_turns)
            + "]\n"
            + node.prompt_template
        )
        if node.last_error.byte_length() > 0:
            out += "\n[Previous Stage Failure Remediation]: " + node.last_error
        if len(node.last_remediations) > 0:
            out += "\n[Critic Remediations]:"
            for ri in range(len(node.last_remediations)):
                out += "\n- " + node.last_remediations[ri]
        if len(node.last_offending_editor_ids) > 0:
            out += "\n[Offending Editor IDs]: "
            for oi in range(len(node.last_offending_editor_ids)):
                if oi > 0:
                    out += ", "
                out += String(node.last_offending_editor_ids[oi])
        var handoff_count = 0
        for ai in range(len(self.artifacts)):
            ref art = self.artifacts[ai]
            if art.consumer_stage == stage_id or art.producer_stage == stage_id - 1:
                if handoff_count == 0:
                    out += "\n[Upstream Artifacts]:"
                out += "\n- (" + director_artifact_kind_label(art.kind) + ") " + art.summary
                handoff_count += 1
        return out^

    def all_passed(self) -> Bool:
        if len(self.nodes) == 0:
            return False
        for i in range(len(self.nodes)):
            if self.nodes[i].status != NODE_PASSED and self.nodes[i].status != NODE_SKIPPED:
                return False
        return True

    def cancel_running_siblings(mut self, exclude_stage_id: Int = -1) -> List[Int]:
        """Cancels all sibling `NODE_RUNNING` stages (releasing their domain locks and invalidating
        their bound sessions) when a critic gate rolls back to a previous world checkpoint (`#089`).

        Cancelled sibling stages return to `NODE_PENDING` so they can be cleanly re-dispatched after
        the rollback/retry completes without mutating the reverted checkpoint.
        """
        var cancelled = List[Int]()
        for i in range(len(self.nodes)):
            if self.nodes[i].status == NODE_RUNNING and self.nodes[i].stage_id != exclude_stage_id:
                var sid = self.nodes[i].stage_id
                self.nodes[i].status = NODE_PENDING
                self.nodes[i].session_id = String("")
                self.nodes[i].last_error = String("cancelled due to sibling stage critic rollback")
                cancelled.append(sid)
                for si in range(len(self.sessions)):
                    if self.sessions[si].stage_id == sid:
                        self.sessions[si].peer_pid = -1
                        self.sessions[si].secret_fd = -1
        return cancelled^

    def complete_stage(
        mut self,
        stage_id: Int,
        verdict: CriticVerdict,
        var artifact: DirectorArtifact,
    ) -> Tuple[Bool, Int, String]:
        """Completes a running stage with a `CriticVerdict` and typed handoff artifact.

        Returns `(stage_passed, next_stage_id, summary)`. On critic failure, marks the stage
        `NODE_ROLLED_BACK`, records the failure artifact, and routes to `retry_target_stage`
        (resetting downstream nodes to `NODE_PENDING`) or halts when retries are exhausted.
        """
        var ni = self._find_node(stage_id)
        if ni < 0:
            return (False, -1, "unknown stage_id")

        var require_gate = self.nodes[ni].require_critic_gate
        var ok = (not require_gate) or verdict.passed
        if artifact.web_preview_source.byte_length() == 0 and verdict.web_preview_source.byte_length() > 0:
            artifact.web_preview_source = verdict.web_preview_source
        self.artifacts.append(artifact^)

        if ok:
            self.nodes[ni].status = NODE_PASSED
            self.nodes[ni].last_error = ""
            self.nodes[ni].last_remediations.clear()
            self.nodes[ni].last_offending_editor_ids.clear()
            var nxt = self.next_ready_stage()
            self.active_stage = nxt
            return (True, nxt, "stage " + self.nodes[ni].name + " passed critic gate")

        # Critic rejected: rollback to stage boundary, cancel any concurrently running sibling stages
        # so they cannot mutate the reverted checkpoint (#089), and route retry if budget allows
        _ = self.cancel_running_siblings(stage_id)
        self.nodes[ni].status = NODE_ROLLED_BACK
        self.nodes[ni].retries_used += 1
        self.nodes[ni].last_remediations = verdict.remediation.copy()
        self.nodes[ni].last_offending_editor_ids = verdict.offending_editor_ids.copy()
        var err_msg = String("")
        for ri in range(len(verdict.remediation)):
            if ri > 0:
                err_msg += "; "
            err_msg += verdict.remediation[ri]
        if err_msg.byte_length() == 0:
            err_msg = String("critic gate failed")
        if len(verdict.offending_editor_ids) > 0:
            err_msg += " [offending_editor_ids="
            for oi in range(len(verdict.offending_editor_ids)):
                if oi > 0:
                    err_msg += ","
                err_msg += String(verdict.offending_editor_ids[oi])
            err_msg += "]"
        self.nodes[ni].last_error = err_msg

        var retry_target = self.nodes[ni].retry_target_stage
        if self.nodes[ni].retries_used <= self.nodes[ni].max_retries and retry_target >= 0:
            var ti = self._find_node(retry_target)
            if ti >= 0:
                self.nodes[ti].status = NODE_PENDING
                self.nodes[ni].status = NODE_PENDING
                self.active_stage = retry_target
                return (
                    False,
                    retry_target,
                    "rolled back tx "
                    + String(self.nodes[ni].checkpoint_tx_id)
                    + " -> retry stage "
                    + self.nodes[ti].name
                    + " ("
                    + String(self.nodes[ni].retries_used)
                    + "/"
                    + String(self.nodes[ni].max_retries)
                    + "): "
                    + err_msg,
                )

        self.nodes[ni].status = NODE_FAILED
        self.halted = True
        self.halt_reason = "stage " + self.nodes[ni].name + " exhausted retries: " + err_msg
        self.active_stage = -1
        return (False, -1, self.halt_reason)

    def to_json(self) -> String:
        var ns = String("[")
        for i in range(len(self.nodes)):
            if i > 0:
                ns += ","
            ns += self.nodes[i].to_json()
        ns += "]"

        var arts = String("[")
        for i in range(len(self.artifacts)):
            if i > 0:
                arts += ","
            arts += self.artifacts[i].to_json()
        arts += "]"

        return (
            '{"workflow":'
            + json_quote(self.workflow_name)
            + ',"goal":'
            + json_quote(self.goal_prompt)
            + ',"active_stage":'
            + String(self.active_stage)
            + ',"all_passed":'
            + ("true" if self.all_passed() else "false")
            + ',"halted":'
            + ("true" if self.halted else "false")
            + ',"halt_reason":'
            + json_quote(self.halt_reason)
            + ',"workspace_trusted":'
            + ("true" if self.workspace_trusted else "false")
            + ',"total_turns_used":'
            + String(self.total_turns_used)
            + ',"total_turn_budget":'
            + String(self.total_turn_budget)
            + ',"stages":'
            + ns
            + ',"artifacts":'
            + arts
            + "}"
        )
