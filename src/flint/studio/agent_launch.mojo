"""Which AI agent Flint Studio starts for its Agents panel, and what it tells it first.

Studio talks to agents over ACP (the Agent Client Protocol) and hands each one its
live MCP v2 socket, so the agent edits the open scene through Studio's own tools.
The agent is chosen, first match wins, from:

  1. `FLINT_AGENT`, a shell command (`FLINT_AGENT=off` turns agents off);
  2. `[agent]` `command = "..."` in the project's `flint.toml`;
  3. the first ACP agent found on `PATH`: `claude-agent-acp` or `claude-code-acp`
     (Claude Code), `gemini --experimental-acp` (Gemini CLI), `codex-acp` (Codex),
     `opencode acp` (opencode).

Nothing starts until the first prompt, so an open Studio costs no agent usage.
"""
from std.ffi import external_call
from flint.platform.os import env_value, file_size, read_bytes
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


@fieldwise_init
struct AgentChoice(Copyable, Movable):
    var command: String  # empty when there is no agent to start
    var label: String  # who the panel says is answering, e.g. "Claude Code"
    var source: Int

    def found(self) -> Bool:
        return self.command.byte_length() > 0

    def describe(self) -> String:
        if self.source == AGENT_SOURCE_OFF:
            return "Agents are off (FLINT_AGENT=off)"
        if not self.found():
            return "No ACP agent found. Install claude-agent-acp, or set [agent] command in flint.toml or FLINT_AGENT"
        var where = String("FLINT_AGENT") if self.source == AGENT_SOURCE_ENV else (
            String("flint.toml") if self.source == AGENT_SOURCE_TOML else String("PATH")
        )
        return self.label + " (" + self.command + ", from " + where + ")"


def is_executable(path: String) -> Bool:
    if path.byte_length() == 0:
        return False
    var owned = path
    return external_call["access", Int32](owned.as_c_string_span(), _X_OK) == 0


def find_on_path(name: String, path_env: String) -> String:
    """The full path of the executable `name` on a `PATH`-style list, or ""."""
    if name.byte_length() == 0:
        return String()
    if name.find("/") >= 0:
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
        var eq = line.find("=")
        if eq <= 0:
            continue
        var key = String(String(line[byte=0:eq]).strip())
        if key != "command":
            continue
        var value = String(line[byte = eq + 1 :])
        # A comment after a quoted value.
        var t = String(value.strip())
        if t.startswith('"'):
            var close = t.find('"', 1)
            if close > 0:
                return String(t[byte=1:close])
        elif t.startswith("'"):
            var close = t.find("'", 1)
            if close > 0:
                return String(t[byte=1:close])
        var hash = t.find("#")
        if hash >= 0:
            t = String(String(t[byte=0:hash]).strip())
        return _unquote(t)
    return String()


def _label_for(command: String) -> String:
    var agents = known_agents()
    var exe = String(String(command.strip()).split(" ")[0])
    var slash = exe.rfind("/")
    if slash >= 0:
        var tail = String(exe[byte = slash + 1 :])
        exe = tail^
    for i in range(len(agents)):
        if agents[i][0] == exe:
            return agents[i][2]
    return exe if exe.byte_length() > 0 else String("Agent")


def resolve_agent(project_root: String, env_agent: String, path_env: String) -> AgentChoice:
    """The agent to start, from the environment, the project's flint.toml, then PATH."""
    var env = String(env_agent.strip())
    if env == "off" or env == "0" or env == "none":
        return AgentChoice(String(), String(), AGENT_SOURCE_OFF)
    if env.byte_length() > 0:
        return AgentChoice(env, _label_for(env), AGENT_SOURCE_ENV)
    var toml_path = (project_root if project_root.byte_length() > 0 else String(".")) + "/flint.toml"
    if file_size(toml_path) > 0:
        var cmd = agent_command_from_toml(String(unsafe_from_utf8=read_bytes(toml_path)))
        if cmd.byte_length() > 0:
            return AgentChoice(cmd, _label_for(cmd), AGENT_SOURCE_TOML)
    var agents = known_agents()
    for i in range(len(agents)):
        var found = find_on_path(agents[i][0], path_env)
        if found.byte_length() > 0:
            return AgentChoice(found + agents[i][1], agents[i][2], AGENT_SOURCE_PATH)
    return AgentChoice(String(), String(), AGENT_SOURCE_NONE)


def resolve_agent_from_env(project_root: String) -> AgentChoice:
    return resolve_agent(project_root, env_value("FLINT_AGENT"), env_value("PATH"))


def role_brief(role: UInt8) -> String:
    """What each Agents-panel role is for, sent ahead of its first prompt."""
    if role == ROLE_SCENE_BUILDER:
        return "You are the Scene Builder: build and arrange the level. Spawn entities and prefabs, set transforms, assign materials and lights, and check your work with render.capture_viewport."
    if role == ROLE_GAMEPLAY_CODER:
        return "You are the Gameplay Coder: write and fix the game's Mojo code. After each edit run code.build_hot_reload and fix every diagnostic it reports before you stop."
    if role == ROLE_LOOKDEV_ARTIST:
        return "You are the Lookdev Artist: tune materials, lighting, post effects and the camera so the game looks right. Compare before and after with render.capture_viewport."
    if role == ROLE_QA_PLAYTESTER:
        return "You are the QA Playtester: play the game with studio.pie_control, look for bugs and rough edges, and report each one with the steps that show it. Do not change code unless asked."
    return "You are helping build a game in Flint Studio."


def session_preamble(role: UInt8, project_root: String) -> String:
    """The context Studio puts in front of a session's first prompt."""
    var root = project_root if project_root.byte_length() > 0 else String(".")
    return (
        "[Flint Studio] You are a copilot inside Flint Studio, the editor of the Flint game engine "
        + "(pure Mojo 1.2). Project folder: " + root + ".\n"
        + role_brief(role) + "\n"
        + "Use the flint-studio MCP tools to see and change the open project: scene.load/scene.save, "
        + "ecs.query_entities, ecs.spawn_entity, ecs.patch_components, entity.set_transform, prefab.spawn, "
        + "material.assign, render.configure_npr_cel, render.trigger_post_fx, render.capture_viewport, "
        + "asset.list, asset.import, nav.bake, physics.raycast_query, studio.pie_control (play, pause, step), "
        + "studio.undo_redo, code.build_hot_reload and code.diagnostics. "
        + "For zero-compile 3D scene composition, mood, lighting, procedural meshes/materials, and camera "
        + "framing, use the Creative 3D Art MCP tools: scene.set_mood, render.set_atmosphere, "
        + "procedural.create_mesh, material.create_procedural, light.spawn, camera.set_view, and "
        + "scene.batch_apply (atomic multi-op batch with one approval gate and one undo step), then "
        + "verify visually with render.capture_viewport. For standalone rapid-iteration Mojo scenes, "
        + "use flint.sketch (Stage3D, bash tools/flint.sh sketch), SurfaceShader (flint.render.surface_shader), "
        + "and see docs/FLINT_ART_RECIPES.md for the full Art Cookbook. "
        + "The user watches every step and can approve, reject or revert it.\n"
        + "When you add a value the user will want to tune by feel (a speed, a distance, a colour, a light), "
        + "register it with flint.devtools.tweaks.TweakPanel (number, toggle, choice, action) and read it "
        + "each frame, so the user can adjust it with F6 while the game runs and save it to tweaks.cfg. "
        + "Keep replies short: say what you changed and what to look at.\n\n"
        + "The user's request:\n"
    )
