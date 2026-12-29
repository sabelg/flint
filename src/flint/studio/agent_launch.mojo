"""Which AI agent Flint Studio starts for its Agents panel, and what it tells it first.

Studio talks to agents over ACP (the Agent Client Protocol) and hands each one its
live MCP v2 socket, so the agent edits the open scene through Studio's own tools.
The agent is chosen, first match wins, from:

  1. `FLINT_AGENT`, a command parsed directly to `argv` (`FLINT_AGENT=off` turns agents off);
  2. `[agent]` `command = "..."` in the project's `flint.toml`, **ONLY** when the workspace's
     canonical path and command hash have been explicitly trusted in the user-local trust registry
     (`$XDG_CONFIG_HOME/flint/trusted_agents.cfg`); untrusted repo commands are never auto-executed;
  3. the first ACP agent found on `PATH`: `claude-agent-acp` or `claude-code-acp`
     (Claude Code), `gemini --experimental-acp` (Gemini CLI), `codex-acp` (Codex),
     `opencode acp` (opencode).

Nothing starts until the first prompt, so an open Studio costs no agent usage.
"""
from std.ffi import external_call
from flint.core.log import state_directory
from flint.net.kex import sha256
from flint.platform.os import (
    env_value,
    file_size,
    make_dirs,
    parent_directory,
    read_bytes,
    real_path,
    write_file_durable,
)
from flint.studio.agent_bus import (
    ROLE_GAMEPLAY_CODER,
    ROLE_LOOKDEV_ARTIST,
    ROLE_QA_PLAYTESTER,
    ROLE_SCENE_BUILDER,
)

comptime AGENT_SOURCE_NONE: Int = 0
comptime AGENT_SOURCE_ENV: Int = 1
comptime AGENT_SOURCE_TOML: Int = 2
comptime AGENT_SOURCE_PATH: Int = 3
comptime AGENT_SOURCE_OFF: Int = 4

comptime _X_OK: Int32 = 1


struct AgentChoice(Copyable, Movable):
    var command: String  # empty when there is no agent to start
    var label: String  # who the panel says is answering, e.g. "Claude Code"
    var source: Int
    var untrusted_toml_command: String  # repo flint.toml command blocked pending explicit trust
    var untrusted_toml_label: String

    def __init__(
        out self,
        command: String = "",
        label: String = "",
        source: Int = AGENT_SOURCE_NONE,
        untrusted_toml_command: String = "",
        untrusted_toml_label: String = "",
    ):
        self.command = command
        self.label = label
        self.source = source
        self.untrusted_toml_command = untrusted_toml_command
        self.untrusted_toml_label = untrusted_toml_label

    def found(self) -> Bool:
        return self.command.byte_length() > 0

    def has_untrusted_toml(self) -> Bool:
        return self.untrusted_toml_command.byte_length() > 0

    def describe(self) -> String:
        if self.source == AGENT_SOURCE_OFF:
            return "Agents are off (FLINT_AGENT=off)"
        if not self.found():
            if self.has_untrusted_toml():
                return (
                    "Untrusted flint.toml [agent] command blocked ("
                    + self.untrusted_toml_command
                    + "). Trust workspace agent explicitly, install claude-agent-acp, or set FLINT_AGENT"
                )
            return "No ACP agent found. Install claude-agent-acp, or set [agent] command in flint.toml or FLINT_AGENT"
        var where = String("FLINT_AGENT") if self.source == AGENT_SOURCE_ENV else (
            String("flint.toml (trusted)") if self.source == AGENT_SOURCE_TOML else String("PATH")
        )
        var desc = self.label + " (" + self.command + ", from " + where + ")"
        if self.has_untrusted_toml():
            desc += " [ignored untrusted flint.toml agent command]"
        return desc^


def _hex_sha256(text: String) -> String:
    var raw = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        raw.append(b)
    var digest = sha256(raw)
    comptime HEX = "0123456789abcdef"
    var hb = HEX.as_bytes()
    var out = List[UInt8](capacity=64)
    for i in range(len(digest)):
        var v = Int(digest[i])
        out.append(hb[(v >> 4) & 0xF])
        out.append(hb[v & 0xF])
    return String(unsafe_from_utf8=out)


def _sanitize_single_line(text: String) -> String:
    var out = List[UInt8](capacity=text.byte_length())
    for b in text.as_bytes():
        if b == 10 or b == 13 or b == 9 or b == 0:
            out.append(UInt8(32))
        else:
            out.append(b)
    return String(unsafe_from_utf8=out)


def trusted_agents_config_path() -> String:
    """User-local persisted trust registry path (`$XDG_CONFIG_HOME/flint/trusted_agents.cfg`,
    falling back to `$HOME/.config/flint/trusted_agents.cfg` or `state_directory()`)."""
    var xdg = String(env_value("XDG_CONFIG_HOME").strip())
    if xdg.byte_length() > 0:
        return xdg + "/flint/trusted_agents.cfg"
    var home = String(env_value("HOME").strip())
    if home.byte_length() > 0:
        return home + "/.config/flint/trusted_agents.cfg"
    return state_directory("flint") + "/trusted_agents.cfg"


def canonical_project_root(project_root: String) -> String:
    """Returns the canonical filesystem path for `project_root`."""
    var root = String(project_root.strip())
    if root.byte_length() == 0:
        root = String(".")
    var rp = real_path(root)
    var canon = rp[1] if rp[0] else root
    while canon.byte_length() > 1 and canon.endswith("/"):
        var trimmed = String(canon[byte = 0 : canon.byte_length() - 1])
        canon = trimmed^
    return canon^


def agent_command_hash(command: String) -> String:
    """SHA-256 hex digest of the normalized `[agent] command` string."""
    return _hex_sha256(String(command.strip()))


def workspace_agent_trust_key(project_root: String, command: String) -> Tuple[String, String]:
    """Returns `(path_sha256_hex, cmd_sha256_hex)` for `(canonical_project_root, command)`."""
    var canon = canonical_project_root(project_root)
    var cmd = String(command.strip())
    return (_hex_sha256(canon), _hex_sha256(cmd))


def is_project_agent_trusted(
    project_root: String,
    command: String,
    trust_file: String = "",
) -> Bool:
    """Returns True iff `(canonical_project_root(project_root), command)` is persisted in the user's trust registry."""
    var cmd = String(command.strip())
    if cmd.byte_length() == 0:
        return False
    var cfg_path = trust_file if trust_file.byte_length() > 0 else trusted_agents_config_path()
    if file_size(cfg_path) <= 0:
        return False
    var key = workspace_agent_trust_key(project_root, cmd)
    var want_path_h = key[0]
    var want_cmd_h = key[1]
    var text = String(unsafe_from_utf8=read_bytes(cfg_path))
    for raw_line in text.split("\n"):
        var line = String(String(raw_line).strip())
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var parts = line.split("\t")
        if len(parts) >= 3 and String(parts[0]) == "v1":
            if String(parts[1]) == want_path_h and String(parts[2]) == want_cmd_h:
                return True
    return False


def trust_project_agent_command(
    project_root: String,
    command: String,
    trust_file: String = "",
) -> Bool:
    """Explicitly trusts `command` for `project_root` and persists it durably to `trusted_agents.cfg`.
    Replaces any prior trusted command for the same canonical project path."""
    var cmd = String(command.strip())
    if cmd.byte_length() == 0:
        return False
    var cfg_path = trust_file if trust_file.byte_length() > 0 else trusted_agents_config_path()
    var pdir = parent_directory(cfg_path)
    if pdir.byte_length() > 0 and pdir != ".":
        _ = make_dirs(pdir)
    var canon = canonical_project_root(project_root)
    var key = workspace_agent_trust_key(project_root, cmd)
    var want_path_h = key[0]
    var want_cmd_h = key[1]

    var kept = List[String]()
    if file_size(cfg_path) > 0:
        var existing = String(unsafe_from_utf8=read_bytes(cfg_path))
        for raw_line in existing.split("\n"):
            var line = String(String(raw_line).strip())
            if line.byte_length() == 0 or line.startswith("#"):
                continue
            var parts = line.split("\t")
            if len(parts) >= 3 and String(parts[0]) == "v1":
                if String(parts[1]) == want_path_h:
                    continue
                kept.append(line)

    var out = String("# Flint Studio trusted workspace [agent] commands (v1)\n")
    for i in range(len(kept)):
        out += kept[i] + "\n"
    out += "v1\t" + want_path_h + "\t" + want_cmd_h + "\t" + _sanitize_single_line(canon) + "\n"
    var bytes = List[UInt8](out.as_bytes())
    return write_file_durable(cfg_path, bytes)


def revoke_project_agent_trust(
    project_root: String,
    trust_file: String = "",
) -> Bool:
    """Removes any persisted `[agent] command` trust entry for `project_root`."""
    var cfg_path = trust_file if trust_file.byte_length() > 0 else trusted_agents_config_path()
    if file_size(cfg_path) <= 0:
        return True
    var want_path_h = _hex_sha256(canonical_project_root(project_root))
    var kept = List[String]()
    var existing = String(unsafe_from_utf8=read_bytes(cfg_path))
    for raw_line in existing.split("\n"):
        var line = String(String(raw_line).strip())
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var parts = line.split("\t")
        if len(parts) >= 3 and String(parts[0]) == "v1":
            if String(parts[1]) == want_path_h:
                continue
            kept.append(line)
    var out = String("# Flint Studio trusted workspace [agent] commands (v1)\n")
    for i in range(len(kept)):
        out += kept[i] + "\n"
    var bytes = List[UInt8](out.as_bytes())
    return write_file_durable(cfg_path, bytes)


def is_executable(path: String) -> Bool:
    if path.byte_length() == 0:
        return False
    var owned = path
    return external_call["access", Int32](owned.as_c_string_span(), _X_OK) == 0


def find_on_path(name: String, path_env: String) -> String:
    """The full path of the executable `name` on a `PATH`-style list, or ""."""
    if name.byte_length() == 0:
        return String()
    if name.find("/").or_else(-1) >= 0:
        return name if is_executable(name) else String()
    for part in path_env.split(":"):
        var dir = String(part)
        if dir.byte_length() == 0:
            continue
        var candidate = dir + "/" + name
        if file_size(candidate) > 0 and is_executable(candidate):
            return candidate
    return String()


def known_agents() -> List[Tuple[String, String, String]]:
    """(executable, arguments, label) for the ACP agents looked for on PATH, in order."""
    var out = List[Tuple[String, String, String]]()
    out.append((String("claude-agent-acp"), String(""), String("Claude Code")))
    out.append((String("claude-code-acp"), String(""), String("Claude Code")))
    out.append((String("gemini"), String(" --experimental-acp"), String("Gemini CLI")))
    out.append((String("codex-acp"), String(""), String("Codex")))
    out.append((String("opencode"), String(" acp"), String("opencode")))
    return out^


def _unquote(text: String) -> String:
    var t = String(text.strip())
    var n = t.byte_length()
    if n >= 2:
        var first = t.as_bytes()[0]
        var last = t.as_bytes()[n - 1]
        if (first == 34 and last == 34) or (first == 39 and last == 39):
            return String(t[byte = 1 : n - 1])
    return t^


def agent_command_from_toml(text: String) -> String:
    """`command` in the `[agent]` table of a flint.toml, or ""."""
    var in_agent = False
    for raw in text.split("\n"):
        var line = String(String(raw).strip())
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        if line.startswith("["):
            in_agent = line.startswith("[agent]")
            continue
        if not in_agent:
            continue
        var eq = line.find("=").or_else(-1)
        if eq <= 0:
            continue
        var key = String(String(line[byte=0:eq]).strip())
        if key != "command":
            continue
        var value = String(line[byte = eq + 1 :])
        # A comment after a quoted value.
        var t = String(value.strip())
        if t.startswith('"'):
            var close = t.find('"', 1).or_else(-1)
            if close > 0:
                return String(t[byte=1:close])
        elif t.startswith("'"):
            var close = t.find("'", 1).or_else(-1)
            if close > 0:
                return String(t[byte=1:close])
        var hash = t.find("#").or_else(-1)
        if hash >= 0:
            t = String(String(t[byte=0:hash]).strip())
        return _unquote(t)
    return String()


def _label_for(command: String) -> String:
    var agents = known_agents()
    var exe = String(String(command.strip()).split(" ")[0])
    var slash = exe.rfind("/").or_else(-1)
    if slash >= 0:
        var tail = String(exe[byte = slash + 1 :])
        exe = tail^
    for i in range(len(agents)):
        if agents[i][0] == exe:
            return agents[i][2]
    return exe if exe.byte_length() > 0 else String("Agent")


def resolve_agent(
    project_root: String,
    env_agent: String,
    path_env: String,
    trust_file: String = "",
) -> AgentChoice:
    """The agent to start, from the environment, trusted project `flint.toml`, then `PATH`.

    Untrusted `[agent] command` entries in `flint.toml` are never returned as the active
    command; they are surfaced via `untrusted_toml_command` so Studio can prompt for explicit
    workspace trust while falling back to safe `PATH` discovery."""
    var env = String(env_agent.strip())
    if env == "off" or env == "0" or env == "none":
        return AgentChoice(String(), String(), AGENT_SOURCE_OFF)
    if env.byte_length() > 0:
        return AgentChoice(env, _label_for(env), AGENT_SOURCE_ENV)
    var untrusted_cmd = String()
    var untrusted_label = String()
    var toml_path = (project_root if project_root.byte_length() > 0 else String(".")) + "/flint.toml"
    if file_size(toml_path) > 0:
        var cmd = agent_command_from_toml(String(unsafe_from_utf8=read_bytes(toml_path)))
        if cmd.byte_length() > 0:
            if is_project_agent_trusted(project_root, cmd, trust_file):
                return AgentChoice(cmd, _label_for(cmd), AGENT_SOURCE_TOML)
            untrusted_cmd = cmd
            untrusted_label = _label_for(cmd)
    var agents = known_agents()
    for i in range(len(agents)):
        var found = find_on_path(agents[i][0], path_env)
        if found.byte_length() > 0:
            return AgentChoice(
                found + agents[i][1],
                agents[i][2],
                AGENT_SOURCE_PATH,
                untrusted_cmd,
                untrusted_label,
            )
    return AgentChoice(String(), String(), AGENT_SOURCE_NONE, untrusted_cmd, untrusted_label)


def resolve_agent_from_env(project_root: String, trust_file: String = "") -> AgentChoice:
    return resolve_agent(project_root, env_value("FLINT_AGENT"), env_value("PATH"), trust_file)


def role_brief(role: UInt8) -> String:
    """What each Agents-panel role is for, sent ahead of its first prompt."""
    if role == ROLE_SCENE_BUILDER:
        return (
            "You are the Scene Builder: build, ground, and arrange the level. "
            + "Inspect spatial health with scene.inspect_semantic (zero floating/clipping, valid NavMesh), "
            + "place and settle props declaratively with scene.solve_layout (previewing with dry_run: true before committing), "
            + "spawn entities/prefabs/materials/lights via scene.batch_apply, and verify every edit with render.capture_multiview."
        )
    if role == ROLE_GAMEPLAY_CODER:
        return "You are the Gameplay Coder: write and fix the game's Mojo code. After each edit run code.build_hot_reload and fix every diagnostic it reports before you stop."
    if role == ROLE_LOOKDEV_ARTIST:
        return (
            "You are the Lookdev Artist: tune materials, lighting, atmosphere, post effects, F6 tweaks (tweaks.list/tweaks.set), "
            + "and camera framing so the scene looks right. Verify exposure, luminance percentiles, Set-of-Mark composition, "
            + "and before/after FLIP diffs across angles using render.capture_multiview."
        )
    if role == ROLE_QA_PLAYTESTER:
        return (
            "You are the QA Playtester: run 100x-realtime invariant playtests with pie.run_playtest (scripted and NavMesh-guided), "
            + "probe interactions with pie.inject_input and studio.pie_control, inspect code.diagnostics, and hand deterministic "
            + ".flrp repros plus failure screenshots to the Gameplay Coder. Do not change code unless asked."
        )
    return "You are helping build a game in Flint Studio."


def session_preamble(role: UInt8, project_root: String, memory_digest: String = "") -> String:
    """The context Studio puts in front of a session's first prompt."""
    var root = project_root if project_root.byte_length() > 0 else String(".")
    var out = (
        "[Flint Studio] You are a copilot inside Flint Studio, the editor of the Flint game engine "
        + "(pure Mojo 1.2). Project folder: " + root + ".\n"
        + role_brief(role) + "\n"
        + "Use the flint-studio MCP tools and live resources (flint://scene/digest, flint://project/schema, "
        + "flint://docs/art_recipes, flint://memory/decisions, flint://memory/style_bible, "
        + "flint://memory/material_library, flint://memory/regressions, flint://memory/digest, "
        + "flint://memory/scene_diff) to inspect and edit the open project: scene.load/scene.save, "
        + "scene.inspect_semantic, scene.diff_since, ecs.query_entities, ecs.inspect_components, "
        + "ecs.spawn_entity, ecs.patch_components, entity.set_transform, scene.solve_layout, prefab.spawn, "
        + "material.assign, tweaks.list/tweaks.set, render.configure_npr_cel, render.trigger_post_fx, "
        + "render.set_stylized_post (supports .flook profiles), render.capture_multiview, "
        + "render.capture_viewport, asset.list, asset.import, nav.bake, physics.raycast_query, "
        + "studio.pie_control, pie.inject_input, pie.run_playtest, studio.undo_redo, "
        + "code.build_hot_reload and code.diagnostics.\n"
        + "Studio 2.0 Autonomous & Wave 2 tools: memory.read/memory.write (.flint/memory/), "
        + "director.plan/director.step/director.scrub_and_capture/director.render_sequence, studio.gate_define/studio.ratchet_verify, "
        + "profiler.capture_frame_breakdown, brush.configure_and_stroke/brush.get_ai_region, ide.open, "
        + "studio.fit_material_from_image (GPU diff_material), studio.preview_neural_transition (MotionBricks), "
        + "world.build_recipe, world.erode_terrain, world.generate_wfc, gameplay.configure_entity, "
        + "physics.make_destructible, and audio.configure_spatial.\n"
        + "For a source-backed model revision use procedural.eval_sdf modes read, preview_patch and apply_patch. "
        + "Read a named placement, pattern, part or material. Keep the target ID and expected_revision, "
        + "then commit with the preview token and preview revision. Use scene.save for handoff.\n"
        + "For zero-compile 3D scene composition, mood, lighting, procedural meshes/materials, and camera "
        + "framing, use the Creative 3D Art MCP tools: scene.set_mood, render.set_atmosphere, "
        + "procedural.create_mesh, material.create_procedural, light.spawn, camera.set_view, "
        + "scene.solve_layout, and scene.batch_apply (atomic multi-op batch with one approval gate and "
        + "one undo step), then verify visually with render.capture_multiview (inline contact sheet + "
        + "Set-of-Mark + exposure/framing telemetry). For standalone rapid-iteration Mojo scenes, "
        + "use flint.sketch (Stage3D, bash tools/flint.sh sketch), SurfaceShader (flint.render.surface_shader), "
        + "and read flint://docs/art_recipes (docs/FLINT_ART_RECIPES.md) for the full Art Cookbook. "
        + "The user watches every step and can approve, reject or revert it.\n"
        + "When you add a value the user will want to tune by feel (a speed, a distance, a colour, a light), "
        + "register it with flint.devtools.tweaks.TweakPanel (number, toggle, choice, action) and read it "
        + "each frame, so the user can adjust it with F6 while the game runs and save it to tweaks.cfg. "
        + "Keep replies short: say what you changed and what to look at.\n"
    )
    if memory_digest.byte_length() > 0:
        out += "\n" + memory_digest + "\n"
    out += "\nThe user's request:\n"
    return out^
