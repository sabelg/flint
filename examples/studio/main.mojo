"""Flint v5 Visual Editor (`Flint Studio`, `examples/studio/main.mojo`).

Standalone AAA Visual Scene Editor, Procedural Kit, Code-to-Scene Workspace & Visual AI Agent Host
powered by the unified Engine v5 spine (`EngineApp`, `WindowPlugin`, `TransformPlugin`, `InputPlugin`,
`PhysicsPlugin`, `RenderPlugin`, `flint.ecs.World`, `flint.scene.Scene`, `PhysicsWorld`,
`ScalableRenderer`):
  - **Interactive Window Mode**:
    - Non-stalling `FRAMES_IN_FLIGHT` async 40-bit `VisBuffer` viewport entity picking (`VisBufferGpuPicker`)
    - Multi-select (`Ctrl`/`Shift`), centroid analytical 3D gizmos (`W` / `E` / `R`, grid/15° snap)
    - `DockSpace` v2 + `StudioHeaderBar` + Floating `ViewportHud` + `CommandPalette` (`Ctrl+K`)
    - Native GPU `CodeDrawer` (Mojo syntax highlight, unified/split diffs, Problems, 1-click Build & Hot-Reload)
    - Visual Agent Studio (`AgentMissionControlPanel` + 3D `AgentTheatre` + live ACP/MCP v2 bridge)
    - Reversible coalesced `EditorTransaction` Undo/Redo (`Ctrl+Z` / `Ctrl+Y`) & `FlintMcpUnixListener`
  - **`--headless-smoke` / `--shots` (`--out <png>`)**:
    Renders a deterministic `1280x720` Studio editor frame (`UI_ANIM_INSTANT`, `ui_time_sec = 0.0`).
  - **`--gallery <dir>`**:
    Renders all 6 deterministic `1280x720` visual showcase shots (`01_edit_default.png` .. `06_play_hud.png`).
  - **`--mcp-stdio`**:
    Runs `McpServerV2` in spec-compliant MCP (`2024-11-05` / `2025-06-18`) JSON-RPC 2.0 `stdio` mode
    (clients must `initialize` first; `structuredContent` only for `2025-06-18`).
  - **`--mcp-connect <sock_path>`**:
    Pure-Mojo bidirectional `stdio <-> AF_UNIX` MCP proxy for live Studio Unix socket sessions.
"""
from flint.studio.creative_actions import tick_creative
from flint.studio.creative_jobs import run_creative_worker
from flint.studio.creative_panel import creative_workflows
from flint.assets.json import parse_json
from flint.assets.json_write import json_text
from flint.studio.autosave import recovery_original
from flint.studio.model_inspector_actions import dispatch_model_inspector
from std.collections import List
from std.ffi import external_call
from std.math import abs, max, min
from std.sys import argv
from std.sys.info import CompilationTarget
from flint.app.engine_app import STAGE_FIRST
from flint.app.window_plugin import WindowStateResource
from flint.assets.asset_plugin import SceneAssetResolver
from flint.assets.image import write_png
from flint.assets.server import AssetServer
from flint.core.build_info import check_flint_version_pin, parse_flint_version_from_toml_bytes
from flint.core.jobs import JobPool, default_worker_count
from flint.core.math import Vec3
from flint.studio.agent_launch import resolve_agent_from_env
from flint.devtools.mcp_v2 import (
    MCP_COOK_WORKER_FLAG,
    MCP_GATE_ALL,
    MCP_GATE_AUTO,
    MCP_GATE_MUTATING,
    FlintMcpUnixListener,
    McpServerV2,
    McpToolEvent,
    default_mcp_socket_path,
    pid_is_descendant_of,
    run_mcp_connect_stdio,
    run_mcp_cook_worker,
)
from flint.render.aaa_render_graph import AaaGpuPassTiming, RgAliasingMetrics
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.input.plugin import InputStateResource
from flint.platform.input import InputState
from flint.platform.os import (
    env_value,
    file_size,
    get_time,
    install_quit_signal_handlers,
    is_directory,
    make_dirs,
    os_sleep_ms,
    parent_directory,
    quit_signal_received,
    read_bytes,
    real_path,
)
from flint.render.swapchain_surface import PRESENT_FIFO
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    RENDER_TIER_2_AAA_VISBUFFER_RT,
    ScalableRenderer,
)
from flint.studio import (
    APPROVAL_AUTO,
    APPROVAL_EDITS,
    APPROVAL_STEP,
    PIE_PLAYING,
    PIE_STOPPED,
    WORKSPACE_AGENT_STUDIO,
    WORKSPACE_CODE_SCENE,
    WORKSPACE_EDIT,
    WORKSPACE_LOOKDEV,
    WORKSPACE_PLAY,
    BridgedMcpEvent,
    FlintStudioState,
    VisBufferGpuPicker,
    fill_instance_entity_maps,
)
from flint.studio.viewport_controller import StudioViewportController
from flint.studio.viewport_transform import ViewportTransform
from flint.studio.studio_app import (
    populate_default_studio_scene,
    upload_default_studio_gpu_assets,
)
from flint.ui.animator import UI_ANIM_INSTANT, UI_ANIM_NORMAL, UI_ANIM_REDUCED
from flint.ui.theme import (
    THEME_FLINT_OBSIDIAN,
    THEME_MIDNIGHT_STUDIO,
    THEME_OKABE_ITO,
    THEME_PAPER_LIGHT,
)


def _attach_studio_window_surface(
    mut win_res: WindowStateResource,
    mut renderer: ScalableRenderer,
    present_mode: UInt32 = PRESENT_FIFO,
) -> Bool:
    """Attaches `renderer` to the active platform window (Wayland/X11/KMS, Cocoa, or Win32)."""
    var fb = win_res.framebuffer_size()
    var sw = max(64, fb[0])
    var sh = max(64, fb[1])
    comptime if CompilationTarget.is_macos():
        if len(win_res.macos_windows) == 0:
            return False
        if not renderer.uses_vulkan():
            return renderer.surface.initialize_headless(sw, sh, present_mode=present_mode)
        var ok = renderer.surface.initialize_macos(
            win_res.macos_windows[0],
            renderer.gpu_slot[0].vk,
            width=sw,
            height=sh,
            present_mode=present_mode,
        )
        renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
        renderer.gpu_slot[0].deferred_readback = not renderer.surface.is_zero_copy_gpu()
        return ok
    elif CompilationTarget.is_linux():
        if len(win_res.windows) == 0:
            return False
        var ok = renderer.attach_window_surface(win_res.windows[0], present_mode=present_mode)
        if renderer.uses_vulkan():
            renderer.gpu_slot[0].deferred_readback = renderer.gpu_slot[0].vk.swapchain == 0
        return ok
    else:
        if len(win_res.win32_windows) == 0:
            return False
        if not renderer.uses_vulkan():
            return renderer.surface.initialize_headless(sw, sh, present_mode=present_mode)
        var ok = renderer.surface.initialize_win32(
            win_res.win32_windows[0],
            renderer.gpu_slot[0].vk,
            width=sw,
            height=sh,
            present_mode=present_mode,
        )
        renderer.gpu_slot[0].display_mode = renderer.surface.display_mode
        renderer.gpu_slot[0].deferred_readback = not renderer.surface.is_zero_copy_gpu()
        return ok


def _present_source_editor_cross_os(
    mut studio: FlintStudioState,
    mut win_res: WindowStateResource,
    inp: InputState,
) -> Bool:
    """Dispatches `studio.source_editor.present` to the active OS `WindowBackend`."""
    comptime if CompilationTarget.is_macos():
        if len(win_res.macos_windows) > 0:
            return studio.source_editor.present(win_res.macos_windows[0], inp, scene_hotkey=False)
        return False
    elif CompilationTarget.is_linux():
        if len(win_res.windows) > 0:
            return studio.source_editor.present(win_res.windows[0], inp, scene_hotkey=False)
        return False
    else:
        if len(win_res.win32_windows) > 0:
            return studio.source_editor.present(win_res.win32_windows[0], inp, scene_hotkey=False)
        return False


def _fill_instance_entity_maps(
    studio: FlintStudioState,
    mut out_inst_to_entity: List[Int],
    mut out_inst_to_bits: List[UInt64],
):
    fill_instance_entity_maps(studio, out_inst_to_entity, out_inst_to_bits)


def _parse_workspace_arg(raw: String) -> Int:
    var s = String(raw.strip()).lower()
    if s == "agent" or s == "agent_studio" or s == "agents":
        return WORKSPACE_AGENT_STUDIO
    if s == "code" or s == "code_scene" or s == "code+scene":
        return WORKSPACE_CODE_SCENE
    if s == "lookdev" or s == "look":
        return WORKSPACE_LOOKDEV
    if s == "play":
        return WORKSPACE_PLAY
    if s == "edit" or s == "default":
        return WORKSPACE_EDIT
    return -1


def _parse_theme_arg(raw: String) -> Int:
    var s = String(raw.strip()).lower()
    if s == "obsidian" or s == "flint_obsidian" or s == "dark":
        return THEME_FLINT_OBSIDIAN
    if s == "midnight" or s == "midnight_studio":
        return THEME_MIDNIGHT_STUDIO
    if s == "okabe" or s == "okabe_ito" or s == "cvd":
        return THEME_OKABE_ITO
    if s == "paper" or s == "paper_light" or s == "light":
        return THEME_PAPER_LIGHT
    return -1


def _parse_anim_mode_arg(raw: String) -> Int:
    var s = String(raw.strip()).lower()
    if s == "normal":
        return UI_ANIM_NORMAL
    if s == "reduced":
        return UI_ANIM_REDUCED
    if s == "instant":
        return UI_ANIM_INSTANT
    return -1


def _parse_size_arg(raw: String) -> Tuple[Int, Int]:
    """`WxH` (64..8192 each) -> (W, H), or (0, 0) when malformed."""
    var b = raw.as_bytes()
    var w = 0
    var h = 0
    var seen_x = False
    var digits = 0
    for i in range(len(b)):
        var c = Int(b[i])
        if c == 120 or c == 88:  # x / X
            if seen_x or digits == 0:
                return (0, 0)
            seen_x = True
            digits = 0
        elif c >= 48 and c <= 57:
            digits += 1
            if digits > 5:
                return (0, 0)
            if seen_x:
                h = h * 10 + (c - 48)
            else:
                w = w * 10 + (c - 48)
        else:
            return (0, 0)
    if not seen_x or digits == 0 or w < 64 or h < 64 or w > 8192 or h > 8192:
        return (0, 0)
    return (w, h)


def _gate_mode_for_session(studio: FlintStudioState, si: Int) -> Int:
    if studio.agent_bus.sessions[si].paused:
        return MCP_GATE_ALL
    var pol = studio.agent_bus.sessions[si].approval_policy
    if pol == APPROVAL_STEP:
        return MCP_GATE_ALL
    if pol == APPROVAL_EDITS:
        return MCP_GATE_MUTATING
    return MCP_GATE_AUTO


def _is_acp_agent_client(mcp: McpServerV2, studio: FlintStudioState, key: Int) -> Bool:
    """True when connection `key` comes from the process tree of the ACP agent Studio launched (its
    `flint --mcp-connect` bridge), proven by the socket's `SO_PEERCRED` pid, not by who connects first."""
    var acp_pid = Int(studio.agent_runtime.acp.proc.pid)
    return acp_pid > 0 and pid_is_descendant_of(mcp.peer_pid_of(key), acp_pid)


def _run_mcp_replays(
    mut mcp: McpServerV2,
    mut studio: FlintStudioState,
    mut assets: AssetServer,
    mut pool: JobPool,
    mut ren: FlintAaaVulkanRenderer,
):
    """Re-runs the gated calls the user approved in the Agents panel, exactly as the agent sent them."""
    var replays = studio.take_mcp_replays()
    for i in range(len(replays)):
        ref ev = replays[i]
        _ = mcp.replay_approved_call_with_renderer(
            ev.effective_client_key(),
            ev.tool_name,
            ev.params_json,
            ev.replay_step_id,
            ev.target_editor_id,
            studio,
            assets,
            pool,
            ren,
        )


def _sync_mcp_gate_from_bus(mut mcp: McpServerV2, mut studio: FlintStudioState):
    """Aligns each MCP client's approval gate with its agent session's policy, releases the sessions
    of closed connections, and lets builds make progress."""
    var dropped = mcp.take_dropped_clients()
    for di in range(len(dropped)):
        studio.release_mcp_client(dropped[di])
    mcp.tick_builds()
    if studio.agent_runtime.has_pending_mcp_auth_binding:
        _ = mcp.sync_director_auth_sessions(studio)
    # Socket clients: each follows the policy of its own agent session, not the one selected in the UI.
    var keys = mcp.client_keys()
    for ki in range(len(keys)):
        var ck = keys[ki]
        if ck <= 0 or not mcp.client_initialized(ck):
            continue
        var caid = studio.agent_for_mcp_client(ck, mcp.client_name_of(ck), _is_acp_agent_client(mcp, studio, ck))
        var csi = studio.agent_bus.find_session_index(caid)
        if csi >= 0:
            mcp.set_client_gate_mode(ck, _gate_mode_for_session(studio, csi))
            # "Approve for turn" lasts while the agent's turn does (AgentBus clears it in end_turn).
            mcp.set_client_turn_allowance(ck, studio.agent_bus.turn_allowance_active(caid))
        else:
            # A socket client with no agent session never runs mutating tools unasked.
            mcp.set_client_gate_mode(ck, MCP_GATE_MUTATING)
            mcp.set_client_turn_allowance(ck, False)
    # The in-process / stdio client (key 0) follows the selected agent. Socket clients that connect
    # before they are mapped start gated: never `MCP_GATE_AUTO` by default.
    var si = studio.agent_bus.find_session_index(studio.agent_bus.selected_agent_id)
    var m = MCP_GATE_AUTO if (si < 0 or si >= len(studio.agent_bus.sessions)) else _gate_mode_for_session(studio, si)
    mcp.default_gate_mode = MCP_GATE_MUTATING if m == MCP_GATE_AUTO else m
    mcp.set_client_gate_mode(0, m)


def _drain_mcp_events_to_studio(mut mcp: McpServerV2, mut studio: FlintStudioState):
    """Bridges live `McpToolEvent`s from `McpServerV2` into `FlintStudioState`'s Visual Agent Theatre."""
    if mcp.peek_tool_event_count() <= 0:
        return
    var raw = mcp.take_tool_events()
    var bridged = List[BridgedMcpEvent](capacity=len(raw))
    for i in range(len(raw)):
        ref r = raw[i]
        var b = BridgedMcpEvent(
            seq=r.seq,
            tool_name=r.tool_name,
            params_json=r.params_json,
            result_json=r.result_json,
            elapsed_ms=r.elapsed_ms,
            ok=r.ok,
            is_mutating=r.is_mutating,
            blocked_by_gate=r.blocked_by_gate,
            agent_id=studio.agent_bus.selected_agent_id,
        )
        b.affected_entities = r.affected_entities.copy()
        b.mcp_client_key = r.client_key
        b.mcp_client_name = r.client_name
        if r.client_key != 0:
            # Socket clients each have their own agent session; key 0 keeps the selected agent.
            b.agent_id = studio.agent_for_mcp_client(r.client_key, r.client_name, _is_acp_agent_client(mcp, studio, r.client_key))
        b.replay_step_id = r.replay_step_id
        if len(b.affected_entities) > 0:
            var target_eid = b.affected_entities[0]
            if target_eid >= 0 and target_eid < len(studio.entities) and studio.is_alive_id(target_eid):
                var tpos = studio.entities[target_eid].translation
                var tsc = studio.entities[target_eid].scale
                b.world_pos = tpos
                b.has_world_pos = True
                b.half_extents = Vec3(
                    max(Float32(0.25), abs(tsc.x) * Float32(0.5)),
                    max(Float32(0.25), abs(tsc.y) * Float32(0.5)),
                    max(Float32(0.25), abs(tsc.z) * Float32(0.5)),
                )
        bridged.append(b^)
    _ = studio.ingest_mcp_events(bridged^)


def _render_deterministic_png(
    mut studio: FlintStudioState,
    assets: AssetServer,
    out_w: Int,
    out_h: Int,
    target_png: String,
    pinned_ui_time: Float32,
) -> Tuple[Bool, Int, Int]:
    """Renders 4 deterministic TSR-converged headless subframes and writes `target_png`."""
    var pdir = parent_directory(target_png)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    var empty_input = InputState()
    studio.set_anim_mode(UI_ANIM_INSTANT)
    studio.ui_time_sec = pinned_ui_time
    for sub in range(4):
        studio.ui_time_sec = pinned_ui_time
        studio.update_camera(Float32(0.0))
        var rend_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_opt and rend_opt.value()[unsafe_offset=0].uses_vulkan():
            rend_opt.value()[unsafe_offset=0].gpu_slot[0].tsr_history_weight = (
                Float32(0.0) if sub == 0 else Float32(0.78)
            )
            rend_opt.value()[unsafe_offset=0].ui_time_sec = pinned_ui_time
        var gms = 4.2
        studio.render_editor_frame(
            out_w,
            out_h,
            gpu_ms=gms,
            mounted_packs=len(assets.mounts),
            mcp_clients=0,
            input=empty_input,
            dt=Float32(1.0 / 60.0),
        )

    var rend_fin = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    var px = List[UInt32]()
    var culled_draws = 0
    if rend_fin and rend_fin.value()[unsafe_offset=0].uses_vulkan():
        ref r = rend_fin.value()[unsafe_offset=0]
        px = r.readback_pixels()
        culled_draws = r.gpu_slot[0].last_culled_meshlet_draws
    var wrote = write_png(target_png, px, out_w, out_h)
    return (wrote, len(studio.ui_ctx.draw_list.prims), culled_draws)


def _run_studio() raises -> Int:
    var mcp_stdio = False
    var mcp_connect_mode = False
    var mcp_connect_sock = String("")
    var headless_smoke = False
    var shots_mode = False
    var gallery_mode = False
    var gallery_dir = String("")
    var out_png = String("")
    var has_out_flag = False
    var project_arg = String("")
    var has_project_flag = False
    var workspace_opt = -1
    var panel_opt = String("")
    var theme_opt = -1
    var anim_mode_opt = -1
    var ui_scale_opt = Float32(-1.0)
    var smoke_w = 0
    var smoke_h = 0

    var args = argv()
    var creative_lane = String("")
    var creative_options = String("")
    if len(args) == 4 and String(args[1]) == "--creative-worker":
        return run_creative_worker(String(args[2]),String(args[3]))
    var exe_path = String(args[0]) if len(args) > 0 else String("flint-studio")
    # Hidden child-process mode: an MCP `assets.list_and_cook` run off the editor's UI thread.
    if len(args) >= 2 and String(args[1]) == MCP_COOK_WORKER_FLAG:
        if len(args) != 6:
            print("[Flint Studio] ERROR: " + String(MCP_COOK_WORKER_FLAG) + " <source_dir> <output.flpk> <cache_dir> <0|1>")
            return 2
        return run_mcp_cook_worker(String(args[2]), String(args[3]), String(args[4]), String(args[5]) == "1")
    var ai = 1
    while ai < len(args):
        var a = String(args[ai])
        if a == "--creative" or a == "--creative-options":
            if ai + 1 >= len(args):
                print("Missing value for "+a)
                return 2
            ai += 1
            if a == "--creative":
                creative_lane = String(args[ai])
            else:
                creative_options = String(args[ai])
        elif a == "--mcp-stdio":
            mcp_stdio = True
        elif a == "--mcp-connect":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --mcp-connect requires a socket path argument.")
                return 1
            ai += 1
            mcp_connect_sock = String(args[ai])
            mcp_connect_mode = True
        elif a.startswith("--mcp-connect="):
            mcp_connect_sock = String(a[byte=14:])
            mcp_connect_mode = True
        elif a == "--headless-smoke":
            headless_smoke = True
        elif a == "--shots":
            shots_mode = True
        elif a == "--gallery":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --gallery requires an output directory argument.")
                return 1
            ai += 1
            gallery_dir = String(args[ai])
            gallery_mode = True
        elif a.startswith("--gallery="):
            gallery_dir = String(a[byte=10:])
            gallery_mode = True
        elif a == "--out":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --out requires a file path argument.")
                return 1
            ai += 1
            out_png = String(args[ai])
            has_out_flag = True
        elif a.startswith("--out="):
            out_png = String(a[byte=6:])
            has_out_flag = True
        elif a == "--project":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --project requires a directory argument.")
                return 1
            ai += 1
            project_arg = String(args[ai])
            has_project_flag = True
        elif a.startswith("--project="):
            project_arg = String(a[byte=10:])
            has_project_flag = True
        elif a == "--workspace":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --workspace requires one of: edit, agent, code, lookdev, play.")
                return 1
            ai += 1
            workspace_opt = _parse_workspace_arg(String(args[ai]))
            if workspace_opt < 0:
                print("[Flint Studio] ERROR: unknown --workspace value: " + String(args[ai]))
                return 1
        elif a.startswith("--workspace="):
            var wraw = String(a[byte=12:])
            workspace_opt = _parse_workspace_arg(wraw)
            if workspace_opt < 0:
                print("[Flint Studio] ERROR: unknown --workspace value: " + wraw)
                return 1
        elif a == "--panel":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --panel requires a dock panel name (e.g. mocap, inspector, agents).")
                return 1
            ai += 1
            panel_opt = String(args[ai])
        elif a.startswith("--panel="):
            panel_opt = String(a[byte=8:])
        elif a == "--theme":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --theme requires one of: obsidian, midnight, okabe, paper.")
                return 1
            ai += 1
            theme_opt = _parse_theme_arg(String(args[ai]))
            if theme_opt < 0:
                print("[Flint Studio] ERROR: unknown --theme value: " + String(args[ai]))
                return 1
        elif a.startswith("--theme="):
            var traw = String(a[byte=8:])
            theme_opt = _parse_theme_arg(traw)
            if theme_opt < 0:
                print("[Flint Studio] ERROR: unknown --theme value: " + traw)
                return 1
        elif a == "--anim-mode":
            if ai + 1 >= len(args):
                print("[Flint Studio] ERROR: --anim-mode requires one of: normal, reduced, instant.")
                return 1
            ai += 1
            anim_mode_opt = _parse_anim_mode_arg(String(args[ai]))
            if anim_mode_opt < 0:
                print("[Flint Studio] ERROR: unknown --anim-mode value: " + String(args[ai]))
                return 1
        elif a.startswith("--anim-mode="):
            var mraw = String(a[byte=12:])
            anim_mode_opt = _parse_anim_mode_arg(mraw)
            if anim_mode_opt < 0:
                print("[Flint Studio] ERROR: unknown --anim-mode value: " + mraw)
                return 1
        elif a == "--ui-scale" and ai + 1 < len(args):
            ai += 1
            try:
                ui_scale_opt = Float32(Float64(String(args[ai])))
            except:
                ui_scale_opt = Float32(2.0)
        elif a.startswith("--ui-scale="):
            try:
                ui_scale_opt = Float32(Float64(String(a[byte=11:])))
            except:
                ui_scale_opt = Float32(2.0)
        elif (a == "--size" and ai + 1 < len(args)) or a.startswith("--size="):
            # `--headless-smoke --size WxH`: render after resizing the renderer away from 1280x720.
            var sraw = String(args[ai + 1]) if a == "--size" else String(a[byte=7:])
            if a == "--size":
                ai += 1
            var parsed = _parse_size_arg(sraw)
            if parsed[0] <= 0:
                print("[Flint Studio] ERROR: --size expects WxH (for example 1600x900), got: " + sraw)
                return 1
            smoke_w = parsed[0]
            smoke_h = parsed[1]
        ai += 1

    # Pure-Mojo stdio <-> AF_UNIX proxy exits immediately with zero GPU/Window initialization
    if mcp_connect_mode:
        return run_mcp_connect_stdio(mcp_connect_sock)

    if has_out_flag:
        if out_png.byte_length() == 0 or is_directory(out_png, follow_symlinks=True):
            print("[Flint Studio] ERROR: --out path must be a file path, not empty or an existing directory: " + out_png)
            return 1

    if gallery_mode and gallery_dir.byte_length() == 0:
        print("[Flint Studio] ERROR: --gallery directory path must be non-empty.")
        return 1

    var has_project_env = False
    if not has_project_flag:
        var env_proj = env_value("FLINT_STUDIO_PROJECT")
        if env_proj.byte_length() > 0:
            project_arg = env_proj
            has_project_env = True

    var project_root = String(".")
    if has_project_flag or has_project_env:
        if project_arg.byte_length() == 0 or not is_directory(project_arg, follow_symlinks=True):
            print("[Flint Studio] ERROR: invalid --project directory: " + project_arg)
            return 1
        var rp = real_path(project_arg)
        if not rp[0] or not is_directory(rp[1], follow_symlinks=True):
            print("[Flint Studio] ERROR: invalid --project directory: " + project_arg)
            return 1
        var clean_p = rp[1]
        while clean_p.byte_length() > 1 and clean_p.as_bytes()[clean_p.byte_length() - 1] == 47:
            var trimmed = String(clean_p[byte=0 : clean_p.byte_length() - 1])
            clean_p = trimmed^
        project_root = clean_p
        if file_size(project_root + "/flint.toml") > 0:
            var toml_bytes = read_bytes(project_root + "/flint.toml")
            var ver_pin = parse_flint_version_from_toml_bytes(toml_bytes)
            var ver_check = check_flint_version_pin(ver_pin)
            if not ver_check[0]:
                print("[Flint Studio] ERROR: " + ver_check[1])
                return 1

    var is_headless = Bool(creative_lane) or mcp_stdio or headless_smoke or shots_mode or gallery_mode
    var out_w = 1280 if is_headless else 1920
    var out_h = 720 if is_headless else 1080
    var render_tier = RENDER_TIER_0_HEADLESS_SIMD if mcp_stdio else RENDER_TIER_2_AAA_VISBUFFER_RT
    var proj_arg = project_root if (has_project_flag or has_project_env) else ""
    var studio = FlintStudioState(
        headless=is_headless,
        render_tier=render_tier,
        width=out_w,
        height=out_h,
        worker_threads=max(1, default_worker_count()),
        project_root=proj_arg,
    )
    # The UI scale follows the window's content scale (Wayland preferred / fractional scale, X11 Xft.dpi / 96,
    # 1.0 on KMS) for the whole session, unless the user chose one (--ui-scale, FLINT_UI_SCALE, or
    # a zoom hotkey, seen as the scale drifting from the one applied here).
    var ui_scale_user = False
    var applied_content_scale = Float32(-1.0)
    var applied_ui_scale = Float32(-1.0)
    if not is_headless:
        var env_sc = env_value("FLINT_UI_SCALE")
        if ui_scale_opt > Float32(0.0):
            studio.set_ui_scale(ui_scale_opt)
            ui_scale_user = True
        elif env_sc.byte_length() > 0:
            try:
                studio.set_ui_scale(Float32(Float64(env_sc)))
            except:
                studio.set_ui_scale(Float32(2.0))
            ui_scale_user = True
        else:
            var cs = Float32(1.0)
            var wres = studio.app.resources.get_ptr[WindowStateResource]()
            if wres:
                cs = wres.value()[unsafe_offset=0].content_scale
            applied_content_scale = cs if cs > Float32(0.0) else Float32(1.0)
            studio.set_ui_scale(applied_content_scale)
            applied_ui_scale = studio.ui_scale
    elif ui_scale_opt > Float32(0.0) and not mcp_stdio:
        # Headless smoke / shots at a HiDPI scale (`--headless-smoke --ui-scale 2`).
        studio.set_ui_scale(ui_scale_opt)
    if has_project_flag or has_project_env:
        studio.asset_browser_dir = project_root
    studio.ensure_memory_loaded(project_root)
    populate_default_studio_scene(studio)
    if not is_headless:
        studio.maybe_show_welcome()
    if not is_headless:
        if studio.autosave_available():
            # A crash or kill left unsaved work behind: offer it instead of silently keeping it on disk.
            studio.push_toast(
                "Unsaved work from an earlier session was found: File -> Recover autosave restores it.",
                1,
                15.0,
            )
        else:
            # Crash work of another scene in this project (File > Recover autosave reopens that scene).
            var recoverable = recovery_original(studio.project_root, studio.autosave_source_path())
            if recoverable:
                studio.push_toast("Unsaved edits for " + recoverable + ". Choose File > Recover autosave.", 1, 12)

    if theme_opt >= 0:
        studio.set_studio_theme(theme_opt)
    if anim_mode_opt >= 0:
        studio.set_anim_mode(anim_mode_opt)
    if workspace_opt >= 0:
        _ = studio.apply_workspace_preset(workspace_opt, Float32(out_w), Float32(out_h))
    if panel_opt.byte_length() > 0:
        if not studio.open_dock_panel(panel_opt):
            print("[Flint Studio] ERROR: unknown --panel value: " + panel_opt)
            studio.shutdown()
            return 1

    var assets_ptr = studio.app.resources.get_ptr_mut[AssetServer]()
    if not assets_ptr:
        print("[Flint Studio] ERROR: AssetServer resource missing.")
        studio.shutdown()
        return 1
    ref assets = assets_ptr.value()[unsafe_offset=0]
    var mcp = McpServerV2(workspace_root=project_root)
    # Socket-client cooks re-run this executable in `MCP_COOK_WORKER_FLAG` mode, off the UI thread.
    var self_exe = real_path("/proc/self/exe")
    if self_exe[0]:
        mcp.cook_helper_exe = self_exe[1]

    if creative_lane:
        var workers = JobPool()
        _ = workers.start(2)
        var rc = 2
        for lane in creative_workflows():
            if creative_lane == "list":
                print(lane.key, lane.title, lane.options)
                rc = 0
            elif lane.key == creative_lane:
                try:
                    var id = mcp.submit_creative(studio, assets, workers, lane, "", creative_options if creative_options else lane.options, False)
                    var receipt = project_root + "/creative/runs/" + id + "/run.json"
                    var saved = parse_json(read_bytes(receipt))
                    print(receipt)
                    print(json_text(saved,saved.root))
                    rc = 0 if saved.text(saved.object_get(saved.root,"state")) == "complete" else 1
                except error:
                    print(String(error))
                    rc = 1
                break
        workers.stop()
        studio.shutdown()
        return rc
    if mcp_stdio:
        studio.allow_lazy_headless_vulkan = True
        mcp.suppress_stdio_on_gpu_init = True
        var mcp_pool = JobPool()
        _ = mcp_pool.start(max(1, default_worker_count()))
        _ = mcp.serve_stdio_loop(studio, assets, mcp_pool)
        mcp_pool.stop()
        studio.shutdown()
        return 0

    var ren_check = studio.app.resources.get_ptr[ScalableRenderer]()
    if not ren_check or not ren_check.value()[unsafe_offset=0].uses_vulkan():
        print("[Flint Studio] ERROR: Vulkan 1.3 driver unavailable.")
        studio.shutdown()
        return 1

    upload_default_studio_gpu_assets(studio)
    var picker = VisBufferGpuPicker()
    var inst_to_ent = List[Int]()
    var inst_to_bits = List[UInt64]()

    if gallery_mode:
        var clean_dir = gallery_dir
        while clean_dir.byte_length() > 1 and clean_dir.as_bytes()[clean_dir.byte_length() - 1] == 47:
            var trimmed = String(clean_dir[byte=0 : clean_dir.byte_length() - 1])
            clean_dir = trimmed^
        _ = make_dirs(clean_dir)
        var shot_names = List[String](capacity=6)
        shot_names.append("01_edit_default.png")
        shot_names.append("02_command_palette.png")
        shot_names.append("03_agent_theatre.png")
        shot_names.append("04_code_scene_split.png")
        shot_names.append("05_pie_running.png")
        shot_names.append("06_play_hud.png")

        for si in range(6):
            studio.configure_gallery_shot(si, out_w, out_h)
            if theme_opt >= 0:
                studio.set_studio_theme(theme_opt)
            var pinned_t = studio.ui_time_sec
            var out_path = clean_dir + "/" + shot_names[si]
            var res = _render_deterministic_png(studio, assets, out_w, out_h, out_path, pinned_t)
            if not res[0]:
                print("[Flint Studio] ERROR: Failed to write gallery PNG -> " + out_path)
                var rf = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                if rf and rf.value()[unsafe_offset=0].uses_vulkan():
                    picker.shutdown(rf.value()[unsafe_offset=0].gpu_slot[0])
                studio.shutdown()
                return 1
            print(
                "[Flint Studio] Gallery ["
                + String(si + 1)
                + "/6] -> "
                + out_path
                + " (UIPrims="
                + String(res[1])
                + ", CulledDraws="
                + String(res[2])
                + ")"
            )

        var rf_done = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rf_done and rf_done.value()[unsafe_offset=0].uses_vulkan():
            picker.shutdown(rf_done.value()[unsafe_offset=0].gpu_slot[0])
        # Restore canonical Edit layout before shutdown so --gallery never leaves Play saved on disk
        studio.workspace_mgr.reset_preset(WORKSPACE_EDIT)
        _ = studio.apply_workspace_preset(WORKSPACE_EDIT, Float32(out_w), Float32(out_h))
        studio.shutdown()
        return 0

    if headless_smoke or shots_mode:
        var target_png = out_png
        if target_png.byte_length() == 0:
            if headless_smoke:
                target_png = "/tmp/flint_studio_smoke.png"
            elif has_project_flag or has_project_env:
                target_png = project_root + "/build/shots/flint_studio.png"
            else:
                target_png = "build/shots/flint_studio.png"

        # Enforce canonical deterministic steady-state frame so `--shots` and `--headless-smoke` match
        if workspace_opt < 0:
            studio.workspace_mgr.reset_preset(WORKSPACE_EDIT)
            _ = studio.apply_workspace_preset(WORKSPACE_EDIT, Float32(out_w), Float32(out_h))
        if panel_opt.byte_length() > 0:
            if not studio.open_dock_panel(panel_opt):
                print("[Flint Studio] ERROR: unknown --panel value: " + panel_opt)
                studio.shutdown()
                return 1
        studio.set_anim_mode(UI_ANIM_INSTANT)
        studio.ui_time_sec = Float32(0.0)
        if smoke_w > 0:
            # A forced resize before the frame, as a window resize would do it.
            var rz = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if rz:
                if not rz.value()[unsafe_offset=0].resize(smoke_w, smoke_h):
                    print("[Flint Studio] ERROR: renderer resize to " + String(smoke_w) + "x" + String(smoke_h) + " failed.")
                    studio.shutdown()
                    return 1
                out_w = rz.value()[unsafe_offset=0].width
                out_h = rz.value()[unsafe_offset=0].height
        var res = _render_deterministic_png(studio, assets, out_w, out_h, target_png, Float32(0.0))

        var rend_fin = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_fin and rend_fin.value()[unsafe_offset=0].uses_vulkan():
            picker.shutdown(rend_fin.value()[unsafe_offset=0].gpu_slot[0])
        if not res[0]:
            print("[Flint Studio] ERROR: Failed to write Studio frame PNG -> " + target_png)
            studio.shutdown()
            return 1

        print(
            "[Flint Studio] Saved " + String(out_w) + "x" + String(out_h) + " Studio frame -> "
            + target_png
            + " (UIPrims=" + String(res[1])
            + ", Entities=" + String(studio.live_entity_count())
            + ", CulledDraws=" + String(res[2]) + ")"
        )
        if panel_opt.byte_length() > 0:
            _ = studio.open_dock_panel("inspector")
        studio.shutdown()
        return 0

    # Interactive Window Mode via `WindowPlugin` + `ScalableRenderer` (Linux Wayland/X11/KMS, macOS Cocoa, Win32)
    var win_ok = False
    var win_opt = studio.app.resources.get_ptr_mut[WindowStateResource]()
    if win_opt and win_opt.value()[unsafe_offset=0].initialized and win_opt.value()[unsafe_offset=0].has_native_window():
        var rend_i = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_i:
            # FIFO: presents pace the loop to the display instead of rendering frames nobody sees.
            _ = _attach_studio_window_surface(
                win_opt.value()[unsafe_offset=0],
                rend_i.value()[unsafe_offset=0],
                present_mode=PRESENT_FIFO,
            )
            # The window may not be the size Studio asked for (HiDPI, a tiling compositor): start at its
            # real framebuffer size, since no resize event will report the difference.
            out_w = max(64, win_opt.value()[unsafe_offset=0].width)
            out_h = max(64, win_opt.value()[unsafe_offset=0].height)
            if rend_i.value()[unsafe_offset=0].width != out_w or rend_i.value()[unsafe_offset=0].height != out_h:
                _ = rend_i.value()[unsafe_offset=0].resize(out_w, out_h)
            win_ok = True

    if not win_ok:
        print("[Flint Studio] No native display (Wayland/X11/KMS/Cocoa/Win32) detected. Use '--headless-smoke', '--shots', or '--gallery'.")
        var rend_s = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if rend_s and rend_s.value()[unsafe_offset=0].uses_vulkan():
            picker.shutdown(rend_s.value()[unsafe_offset=0].gpu_slot[0])
        studio.shutdown()
        return 1

    # Shortcuts follow the keyboard layout's labels (Ctrl+Z is the key marked Z on AZERTY/QWERTZ).
    var inp_cfg = studio.app.resources.get_ptr_mut[InputStateResource]()
    if inp_cfg:
        inp_cfg.value()[unsafe_offset=0].input.layout_shortcuts = True
    # Ctrl+C / SIGTERM / a closed terminal: autosave and shut down normally (MCP socket removed).
    _ = install_quit_signal_handlers()

    var mcp_sock = FlintMcpUnixListener(default_mcp_socket_path())
    if mcp_sock.active and mcp_sock.socket_path.byte_length() > 0:
        studio.agent_runtime.acp.configure_studio_mcp_socket(exe_path, mcp_sock.socket_path)
    # The Agents panel's AI agent: FLINT_AGENT, then trusted [agent] command in flint.toml, then an ACP agent on PATH.
    # Untrusted repo commands in flint.toml are never auto-executed and require explicit trust via trust_project_agent().
    # It starts on the first prompt via direct execvp (never /bin/sh -c) and reaches the open scene through MCP.
    var agent_root = real_path(project_root)
    var agent_cwd = agent_root[1] if agent_root[0] else project_root
    var agent_choice = resolve_agent_from_env(agent_cwd)
    _ = make_dirs(agent_cwd + "/build")
    studio.agent_runtime.configure_agent(
        agent_choice,
        agent_cwd,
        mcp_sock.socket_path if mcp_sock.active else String(),
        exe_path,
        agent_cwd + "/build/flint_agent.log",
    )
    print("[Flint Studio] Agent: " + agent_choice.describe())
    if agent_choice.has_untrusted_toml():
        print(
            "[Flint Studio] Security: ignored untrusted flint.toml [agent] command ("
            + agent_choice.untrusted_toml_command
            + "); approve workspace trust explicitly to enable it."
        )
    var mcp_pool = JobPool()
    _ = mcp_pool.start(2)
    var pending_pick_ctrls = List[Tuple[UInt64, Int]]()  # (pick request id, bit0 Shift-add | bit1 Ctrl-toggle)
    # Left press on empty viewport space: a click picks on release, a drag becomes a marquee.
    var press_pending = False
    var press_x = Float32(0.0)
    var press_y = Float32(0.0)
    var press_additive = False
    var press_toggle = False
    var resume_swapchain = False
    var ide_quit_warned = False
    var next_gpu_recovery_at = Float64(0.0)
    var t_last = get_time()

    while True:
        studio.app.schedule.run_stage(
            STAGE_FIRST, studio.app.world, studio.app.resources, studio.app.pool, studio.app.commands
        )
        studio.app.world.flush_commands(studio.app.commands)

        var w_opt = studio.app.resources.get_ptr_mut[WindowStateResource]()
        if not w_opt or not w_opt.value()[unsafe_offset=0].initialized:
            break
        ref win_res = w_opt.value()[unsafe_offset=0]
        var quit_sig = quit_signal_received()
        if quit_sig != 0:
            # Not interactive: keep the work as an autosave (offered on the next start) and shut down.
            if studio.dirty:
                _ = studio.write_autosave()
            var sig_note = String(" (unsaved work autosaved).") if studio.dirty else String(".")
            print("[Flint Studio] Signal " + String(quit_sig) + " received: shutting down" + sig_note)
            break
        if win_res.close_requested:
            # The text workspace hides the scene UI, so the unsaved-changes modal could never show.
            var ide_live = studio.source_editor.pty.fd >= 0
            if studio.source_editor.visible:
                studio.source_editor.visible = False
                if resume_swapchain and win_res.has_native_window():
                    var r_back = studio.app.resources.get_ptr_mut[ScalableRenderer]()
                    if r_back:
                        _ = _attach_studio_window_surface(win_res, r_back.value()[unsafe_offset=0], present_mode=PRESENT_FIFO)
                    resume_swapchain = False
            var hold = False
            if studio.dirty and not studio.quit_requested:
                hold = True
                _ = studio.request_quit()
            if ide_live and not ide_quit_warned and not studio.quit_requested:
                # The TurboMojo session ends with Studio: say so once before it does.
                hold = True
                ide_quit_warned = True
                studio.push_toast("TurboMojo is still running and closes with Studio: save its buffers, then close again to quit.", 1, 8.0)
            if hold:
                win_res.clear_close_request()
            else:
                break
        if studio.quit_requested:
            break
        if win_res.resized:
            out_w = max(64, win_res.width)
            out_h = max(64, win_res.height)
            var r_opt = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if r_opt:
                _ = r_opt.value()[unsafe_offset=0].resize(out_w, out_h)
        if not ui_scale_user:
            if applied_ui_scale > Float32(0.0) and abs(studio.ui_scale - applied_ui_scale) > Float32(1.0e-3):
                ui_scale_user = True  # a zoom hotkey: the user's scale from now on
            elif win_res.content_scale > Float32(0.0) and abs(win_res.content_scale - applied_content_scale) > Float32(1.0e-3):
                applied_content_scale = win_res.content_scale
                studio.set_ui_scale(applied_content_scale)
                applied_ui_scale = studio.ui_scale

        var now = get_time()
        var dt = Float32(min(0.05, max(0.001, now - t_last)))
        t_last = now
        tick_creative(mcp,studio,assets,mcp_pool)
        dispatch_model_inspector(mcp, studio)
        _ = studio.tick_autosave(dt)

        var inp_opt = studio.app.resources.get_ptr[InputStateResource]()
        var frame_input = inp_opt.value()[unsafe_offset=0].input.copy() if inp_opt else InputState()

        if studio.source_editor.visible:
            # The TurboMojo terminal takes text (IME commits go to its PTY); the scene UI is not drawn.
            win_res.set_text_input(True, Float32(8.0), Float32(8.0), Float32(2.0), Float32(18.0))
        if _present_source_editor_cross_os(studio, win_res, frame_input):
            # Track held keys across the focus boundary so returning with Ctrl+F8
            # cannot trigger the scene's F8 binding again on the following frame.
            studio.input_map.update(frame_input, dt)
            var editor_renderer = studio.app.resources.get_ptr_mut[ScalableRenderer]()
            if editor_renderer:
                ref renderer = editor_renderer.value()[unsafe_offset=0]
                if studio.source_editor.visible and renderer.surface.is_zero_copy_gpu():
                    # The text workspace presents a cached, pixel-aligned frame.
                    _ = win_res.detach_vulkan(renderer.gpu_slot[0].vk)
                    _ = renderer.surface.initialize_headless(out_w, out_h)
                    resume_swapchain = True
                elif not studio.source_editor.visible and resume_swapchain:
                    _ = _attach_studio_window_surface(win_res, renderer, present_mode=PRESENT_FIFO)
                    resume_swapchain = False
                _ = assets.tick(now)
                var res_ed = studio.app.resources.get_ptr_mut[SceneAssetResolver]()
                if res_ed and assets.hot_reloads_applied > res_ed.value()[].hot_reloads_applied:
                    res_ed.value()[].resolve_world(studio.app.world, assets, studio.app.resources)
                    studio.sync_flmat_studio_styles()
                    studio.asset_browser_scanned = False
                _sync_mcp_gate_from_bus(mcp, studio)
                _run_mcp_replays(mcp, studio, assets, mcp_pool, renderer.gpu_slot[0])
                mcp.poll_jobs(studio)
                _ = mcp_sock.poll_once_with_renderer(mcp, studio, assets, mcp_pool, renderer.gpu_slot[0])
                _drain_mcp_events_to_studio(mcp, studio)
                studio.code_drawer.mirror_problem_store(mcp.diagnostics_store)
            studio.gizmo_drag_cancel()
            press_pending = False
            studio.marquee_active = False
            continue

        # Harvest completed non-stalling async GPU viewport picks from previous frames
        var r_pick = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_pick and r_pick.value()[unsafe_offset=0].uses_vulkan():
            while True:
                var harvested = picker.poll_completed_pick_entry(r_pick.value()[unsafe_offset=0].gpu_slot[0])
                if not harvested:
                    break
                var entry = harvested.value()
                var h_req_id = entry[0]
                var pres = entry[1]
                var pick_mods = 0  # bit 0: Shift adds, bit 1: Ctrl toggles
                var kept = List[Tuple[UInt64, Int]](capacity=len(pending_pick_ctrls))
                for pi in range(len(pending_pick_ctrls)):
                    if pending_pick_ctrls[pi][0] == h_req_id:
                        pick_mods = pending_pick_ctrls[pi][1]
                    else:
                        kept.append(pending_pick_ctrls[pi])
                pending_pick_ctrls = kept^
                var pick_hit = (
                    pres.hit
                    and pres.entity_id >= 0
                    and studio.is_alive_id(pres.entity_id)
                    and (pres.entity_bits == 0 or studio.resolve_entity(pres.entity_id).to_bits() == pres.entity_bits)
                )
                # A hit on a locked entity is ignored rather than clearing the selection.
                if not (pick_hit and studio.is_entity_locked(pres.entity_id)):
                    studio.click_select(pres.entity_id, pick_hit, (pick_mods & 1) != 0, (pick_mods & 2) != 0)
            while True:
                var box_h = picker.poll_box_pick_ids()
                if not box_h[0]:
                    break
                var b_add = studio.viewport_ctrl.last_box_pick_additive
                var b_tog = studio.viewport_ctrl.last_box_pick_toggle
                if not b_add and not b_tog:
                    studio.clear_selection()
                for bi in range(len(box_h[2])):
                    var beid = box_h[2][bi]
                    if studio.is_alive_id(beid) and (not studio.is_entity_locked(beid)) and studio.entities[beid].visible:
                        studio.select_entity(beid, multi_select=True, add_only=not b_tog)

        if studio.handle_command_menu(frame_input, out_w, out_h):
            # Record held keys without sending menu gestures to the scene.
            studio.input_map.update(frame_input, dt)
            frame_input = InputState()
        elif not studio.process_editor_input(frame_input, dt):
            break
        if studio.quit_requested:
            break

        var vp_rect = studio.viewport_rect(out_w, out_h)

        var mx = frame_input.last_mouse_x
        var my = frame_input.last_mouse_y
        var in_vp = vp_rect.contains(mx, my)

        var _ui_s = studio.effective_ui_scale()
        # The renderer projects over the whole window; the panel rect is only the clip/input region.
        var vxf = ViewportTransform.from_physical(vp_rect, out_w, out_h, _ui_s)
        var ui_blocks_vp = (
            studio.dock.dragging_node >= 0
            or studio.dock.hovered_splitter_node >= 0
            or studio.wants_mouse_at(mx, my)
            or studio.ui_ctx.wants_mouse_at(mx / _ui_s, my / _ui_s)
            or studio.menu.bar.group >= 0
            or studio.pie.mode != PIE_STOPPED
        )
        studio.viewport_xf = vxf
        studio.viewport_hovered = in_vp and not ui_blocks_vp
        var alt_down = frame_input.key_down(342) or frame_input.key_down(346)
        var ctrl_down = frame_input.key_down(341) or frame_input.key_down(345)
        var shift_down = frame_input.key_down(340) or frame_input.key_down(344)
        var cancel_pressed = (
            studio.pie.mode != PIE_STOPPED
            or studio.ui_ctx.modal_depth > 0
            or studio.ui_ctx.had_modal_prev_frame
            or frame_input.mouse_pressed(1)
            or (frame_input.key_pressed(256) and not studio.wants_keyboard())
        )
        if cancel_pressed:
            # Esc / right-click / a modal / Play abandon the drag: the selection goes back to its start pose.
            studio.gizmo_drag_cancel()
            press_pending = False
            studio.marquee_active = False

        var brush_blocks_pick = studio.is_brush_active()
        if brush_blocks_pick:
            press_pending = False
            studio.marquee_active = False

        if frame_input.mouse_pressed(0) and in_vp and not ui_blocks_vp and not alt_down and not brush_blocks_pick:
            if not studio.gizmo_try_begin(mx, my):
                press_pending = True
                press_x = mx
                press_y = my
                press_additive = shift_down and not ctrl_down
                press_toggle = ctrl_down

        if studio.gz_dragging and frame_input.mouse_down(0):
            _ = studio.gizmo_drag_update(mx, my)

        if press_pending and frame_input.mouse_down(0):
            if not studio.marquee_active and abs(mx - press_x) + abs(my - press_y) > Float32(5.0) * _ui_s:
                studio.marquee_active = True
            if studio.marquee_active:
                studio.marquee_x0 = press_x
                studio.marquee_y0 = press_y
                studio.marquee_x1 = mx
                studio.marquee_y1 = my

        if not frame_input.mouse_down(0):
            if studio.gz_dragging:
                studio.gizmo_drag_end()
            if press_pending:
                if studio.marquee_active:
                    var r_box = studio.app.resources.get_ptr[ScalableRenderer]()
                    if r_box and r_box.value()[unsafe_offset=0].uses_vulkan():
                        _ = studio.viewport_ctrl.queue_box_pick(
                            picker,
                            Int(press_x),
                            Int(press_y),
                            Int(mx),
                            Int(my),
                            additive=press_additive,
                            toggle=press_toggle,
                        )
                    else:
                        _ = studio.marquee_select(press_x, press_y, mx, my, press_additive, toggle=press_toggle)
                else:
                    # Click (no drag): pick what is under the release point (forwarding `is_ortho` & `ortho_half_height`).
                    var r_rel = studio.app.resources.get_ptr[ScalableRenderer]()
                    if r_rel and r_rel.value()[unsafe_offset=0].uses_vulkan():
                        if picker.has_pending_pick:
                            var stale_id = picker.queued_request_id
                            var kept = List[Tuple[UInt64, Int]](capacity=len(pending_pick_ctrls))
                            for pi in range(len(pending_pick_ctrls)):
                                if pending_pick_ctrls[pi][0] != stale_id:
                                    kept.append(pending_pick_ctrls[pi])
                            pending_pick_ctrls = kept^
                        var req_id = StudioViewportController.queue_point_pick(
                            picker,
                            Int(press_x),
                            Int(press_y),
                            studio.cam_ortho,
                            studio.cam_ortho_half_height,
                        )
                        pending_pick_ctrls.append((req_id, (1 if press_additive else 0) | (2 if press_toggle else 0)))
                    else:
                        # Software renderer: pick with the CPU scene raycast instead of the GPU id buffer.
                        var ray = (
                            vxf.ray_logical_ortho(
                                press_x / _ui_s,
                                press_y / _ui_s,
                                studio.cam_pos,
                                studio.cam_fwd,
                                studio.cam_right,
                                studio.cam_up,
                                studio.cam_ortho_half_height,
                            )
                            if studio.cam_ortho
                            else vxf.ray_phys(press_x, press_y, studio.cam_pos, studio.cam_fwd, studio.cam_right, studio.cam_up, studio.fov_y_deg)
                        )
                        var hit = studio.raycast_scene(ray.origin, ray.dir)
                        var hit_ok = hit.hit and studio.is_alive_id(hit.entity_id)
                        if not (hit_ok and studio.is_entity_locked(hit.entity_id)):
                            studio.click_select(hit.entity_id, hit_ok, press_additive, press_toggle)
                press_pending = False
                studio.marquee_active = False

        # Arrow-key nudges (one grid step) when the viewport has focus and no text field does.
        if studio.arrows_drive_nudge():  # the same test that stops the arrows orbiting the camera
            var nx = (1 if frame_input.key_pressed(262) else 0) - (1 if frame_input.key_pressed(263) else 0)
            var nz = (1 if frame_input.key_pressed(265) else 0) - (1 if frame_input.key_pressed(264) else 0)
            var ny = (1 if frame_input.key_pressed(266) else 0) - (1 if frame_input.key_pressed(267) else 0)
            if nx != 0 or ny != 0 or nz != 0:
                _ = studio.nudge_selection(nx, ny, nz)

        _ = assets.tick(now)
        # A lost device (driver reset, GPU hang, eGPU unplug) is rebuilt instead of leaving a frozen
        # window; a failed attempt is retried every 2 s, sleeping meanwhile instead of spinning.
        var r_dev = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        if r_dev and r_dev.value()[unsafe_offset=0].uses_vulkan() and r_dev.value()[unsafe_offset=0].gpu_slot[0].is_device_lost():
            if now >= next_gpu_recovery_at:
                if r_dev.value()[unsafe_offset=0].gpu_slot[0].recover_from_device_loss():
                    picker = VisBufferGpuPicker()  # its buffers died with the old device
                    pending_pick_ctrls.clear()
                    press_pending = False
                    next_gpu_recovery_at = 0.0
                    studio.push_toast("The GPU device was lost and has been recreated.", 1, 6.0)
                else:
                    if next_gpu_recovery_at <= 0.0:
                        studio.push_toast("The GPU device was lost; retrying every 2 s. Save your work (Ctrl+S).", 2, 10.0)
                    next_gpu_recovery_at = now + 2.0
            if r_dev.value()[unsafe_offset=0].gpu_slot[0].is_device_lost():
                os_sleep_ms(50)
        # Clipboard: the OS selection feeds a paste; a copy or cut in a text field goes out to it.
        if studio.ui_ctx.wants_clipboard_paste(frame_input):
            var w_clip = studio.app.resources.get_ptr_mut[WindowStateResource]()
            if w_clip and w_clip.value()[unsafe_offset=0].has_native_window():
                var os_text = w_clip.value()[unsafe_offset=0].clipboard_get()
                if os_text.byte_length() > 0:
                    studio.ui_ctx.set_clipboard(os_text)
        var r_mcp = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        var gms = 0.0
        var live_gpu_timings = List[AaaGpuPassTiming]()
        var live_rg_alias = RgAliasingMetrics(0, 0, 0, Float32(0.0), 0, 0)
        if r_mcp and r_mcp.value()[unsafe_offset=0].uses_vulkan():
            _sync_mcp_gate_from_bus(mcp, studio)
            _run_mcp_replays(mcp, studio, assets, mcp_pool, r_mcp.value()[unsafe_offset=0].gpu_slot[0])
            mcp.poll_jobs(studio)
            _ = mcp_sock.poll_once_with_renderer(mcp, studio, assets, mcp_pool, r_mcp.value()[unsafe_offset=0].gpu_slot[0])
            _drain_mcp_events_to_studio(mcp, studio)
            # Read-only: MCP `code.build_hot_reload` diagnostics show up in the drawer's Problems.
            studio.code_drawer.mirror_problem_store(mcp.diagnostics_store)
            gms = r_mcp.value()[unsafe_offset=0].gpu_slot[0].render_graph.total_gpu_ms
            live_gpu_timings = r_mcp.value()[unsafe_offset=0].gpu_slot[0].get_gpu_pass_timings()
            live_rg_alias = r_mcp.value()[unsafe_offset=0].gpu_slot[0].get_render_graph_aliasing_metrics()

        if studio.pie.mode == PIE_PLAYING:
            _ = studio.step_pie_frame(dt)

        studio.render_editor_frame(
            out_w,
            out_h,
            gpu_ms=gms,
            mounted_packs=len(assets.mounts),
            mcp_clients=mcp_sock.client_count(),
            input=frame_input,
            dt=dt,
            gpu_pass_timings=live_gpu_timings,
            rg_aliasing=live_rg_alias,
        )
        _fill_instance_entity_maps(studio, inst_to_ent, inst_to_bits)
        if studio.ui_ctx.has_clipboard_out():
            var clip_out = studio.ui_ctx.take_clipboard_out()
            var w_cout = studio.app.resources.get_ptr_mut[WindowStateResource]()
            if w_cout and w_cout.value()[unsafe_offset=0].has_native_window():
                w_cout.value()[unsafe_offset=0].clipboard_set(clip_out)

        var r_post = studio.app.resources.get_ptr_mut[ScalableRenderer]()
        var zero_copy = False
        if r_post:
            ref renderer = r_post.value()[unsafe_offset=0]
            zero_copy = renderer.surface.is_zero_copy_gpu()
            if renderer.uses_vulkan():
                _ = picker.dispatch_pending_pick(renderer.gpu_slot[0], inst_to_ent, inst_to_bits)
            if not zero_copy:
                var frame_px = renderer.readback_pixels()
                var w_p = studio.app.resources.get_ptr_mut[WindowStateResource]()
                if w_p and w_p.value()[unsafe_offset=0].has_native_window():
                    w_p.value()[unsafe_offset=0].present_pixels(frame_px, renderer.width, renderer.height)

        # Frame pacing. A FIFO swapchain paces itself. The CPU present path waits for the compositor's
        # frame callback (Wayland; X11/Cocoa/Win32 cap their own presents). An unfocused or minimized
        # window blocks in wait_events instead of rendering flat out: 10 Hz idle, 30 Hz while agents or Play need it.
        var w_pace = studio.app.resources.get_ptr_mut[WindowStateResource]()
        if w_pace and w_pace.value()[unsafe_offset=0].has_native_window():
            if not w_pace.value()[unsafe_offset=0].focused:
                var busy = mcp_sock.client_count() > 0 or studio.pie.mode == PIE_PLAYING
                _ = w_pace.value()[unsafe_offset=0].wait_events(33 if busy else 100)
            elif not zero_copy:
                w_pace.value()[unsafe_offset=0].wait_for_frame(17)

    if studio.creative.active_id:
        studio.creative.request = "cancel"
        tick_creative(mcp, studio, assets, mcp_pool)
    mcp.shutdown_jobs()
    mcp_sock.close()
    mcp_pool.stop()
    var r_end = studio.app.resources.get_ptr_mut[ScalableRenderer]()
    if r_end and r_end.value()[unsafe_offset=0].uses_vulkan():
        picker.shutdown(r_end.value()[unsafe_offset=0].gpu_slot[0])
    studio.shutdown()
    return 0


def main() raises:
    var rc = _run_studio()
    if rc != 0:
        external_call["exit", NoneType](Int32(rc))
