"""Console variables: named settings a developer changes while the game runs.

Each one has a `CVAR_` constant, used at every call site, and a line in the
table in `cvar_entry`. Code reads `cvars.on(CVAR_DEBUG_DRAW)`, which is a list
lookup, so reading one on a hot path costs nothing worth noticing; names are
only for people, through the console and `FLINT_CVARS`.

They are presentation. `NativeRuntime` owns them and nothing inside a tick may
read them, so no console variable can change the simulation, a replay or a
save. Settings a player owns stay in the settings menu. The one that reaches
the simulation, physics.serial, is copied in between ticks and only changes
which thread solves what: the solver gives the same bits either way
(tests/test_solver.mojo).

`FLINT_CVARS="debug.draw=1,debug.lights=1"` sets them at start. A flag written
alone, as in `FLINT_CVARS=debug.draw`, turns on.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min
from flint.core.memory import MEM_TAGS, mem_tag_key, default_budget_mib
from flint.core.resource import Resource
from flint.platform.os import env_now, read_bytes, write_file_durable


def _cvar_hash64(name: StaticString) -> UInt64:
    """Self-contained FNV-1a + SplitMix64 resource ID hash (decoupled from `flint.app` & `comp_hash64`)."""
    var bytes = name.as_bytes()
    var h = UInt64(0xCBF29CE484222325)
    for i in range(len(bytes)):
        h = (h ^ UInt64(bytes[i])) * UInt64(0x100000001B3)
    h ^= h >> 30
    h *= UInt64(0xBF58476D1CE4E5B9)
    h ^= h >> 27
    h *= UInt64(0x94D049BB133111EB)
    h ^= h >> 31
    return h if h != 0 else UInt64(1)

comptime CVAR_DEBUG_DRAW: Int = 0
comptime CVAR_DEBUG_PLAYER: Int = 1
comptime CVAR_DEBUG_ENEMIES: Int = 2
comptime CVAR_DEBUG_BODIES: Int = 3
comptime CVAR_DEBUG_COLLISION: Int = 4
comptime CVAR_DEBUG_CHUNKS: Int = 5
comptime CVAR_DEBUG_LIGHTS: Int = 6
comptime CVAR_DEBUG_CAMERA: Int = 7
comptime CVAR_DEBUG_LABELS: Int = 8
comptime CVAR_DEBUG_RANGE: Int = 9
comptime CVAR_LOG_LEVEL: Int = 10
comptime CVAR_LOG_ECHO: Int = 11
comptime CVAR_GPU_FENCE_MS: Int = 12
comptime CVAR_GPU_HANG_LIMIT: Int = 13
comptime CVAR_MEM_OVERLAY: Int = 14
comptime CVAR_MEM_DUMP: Int = 15
comptime CVAR_DEBUG_AREAS: Int = 16
comptime CVAR_TERRAIN_GPU_MESH: Int = 17
comptime CVAR_TERRAIN_MESH_BUDGET: Int = 18
comptime CVAR_DEBUG_CONTACTS: Int = 19  # the physics debug views (package 2.11)
comptime CVAR_DEBUG_NORMALS: Int = 20
comptime CVAR_DEBUG_IMPULSES: Int = 21
comptime CVAR_DEBUG_ISLANDS: Int = 22
comptime CVAR_DEBUG_COLOURS: Int = 23
comptime CVAR_DEBUG_SLEEP: Int = 24
comptime CVAR_DEBUG_AABBS: Int = 25
comptime CVAR_DEBUG_COM: Int = 26
comptime CVAR_PHYSICS_SERIAL: Int = 27  # the solver's forced serial path (package 2.2)
comptime CVAR_DEBUG_JOINTS: Int = 28
comptime CVAR_DEBUG_FORCES: Int = 29  # field volumes, water and ropes (package 2.12)
comptime CVAR_DEBUG_WIND: Int = 30    # the wind field as arrows, and the vorticles
comptime CVAR_DIG_PREVIEW: Int = 31   # what the next punch or tear would take (package 2.6)
comptime CVAR_TERRAIN_RESET: Int = 32  # rebuild the layer's terrain from its brushes, once
comptime CVAR_TERRAIN_RESET_HERE: Int = 33  # put the layer's own terrain back within this many metres of the player, once
comptime CVAR_PARTICLES_GPU: Int = 34  # particles simulated and drawn on the GPU (package 2.7)
comptime CVAR_PARTICLES_STATS: Int = 35  # the GPU particle counters on the debug HUD
comptime CVAR_DEBUG_GROUND: Int = 36  # loose ground and cave-ins (package 2.8)
comptime CVAR_GROUND_DEMO: Int = 37  # build loose-ground test pieces ahead of the player, once
comptime CVAR_DEBUG_FIELDS: Int = 38  # field blocks, burning cells, element states (package 2.9)
comptime CVAR_FIELDS_DEMO: Int = 39  # build field test pieces ahead of the player, once
comptime CVAR_CAMERA_DITHER: Int = 40  # occluders thin out around the player (package 3.2)
comptime CVAR_SKIN_METHOD: Int = 41  # how skinned meshes deform (package 3.4)
comptime CVAR_SKIN_GPU: Int = 42     # skin on the GPU when a GPU backend draws
comptime CVAR_SKILLS_DEMO: Int = 43   # all traversal skills unlocked and test pieces ahead of the player, once (package 3.8)
comptime CVAR_FORMS_DEMO: Int = 44    # every form unlocked and test pieces ahead of the player, once (package 3.9)
# Package 2.13: the effects library, its comfort scales (3.15's options set
# them) and its demo and debug view.
comptime CVAR_FX: Int = 45
comptime CVAR_FX_VIGNETTE: Int = 46
comptime CVAR_FX_LOW_HEALTH: Int = 47
comptime CVAR_FX_SPEED_LINES: Int = 48
comptime CVAR_FX_DROPLETS: Int = 49
comptime CVAR_FX_DEMO: Int = 50
comptime CVAR_DEBUG_FX: Int = 51
# Package 2.14: movers and layer mechanics.
comptime CVAR_MECH_DEMO: Int = 52
comptime CVAR_DEBUG_MECH: Int = 53
comptime CVAR_LOGIC_DEMO: Int = 54  # package 3.13
comptime CVAR_MEM_BUDGET: Int = 55  # mem.budget.<tag>, one per memory tag, in tag order
comptime CVAR_COUNT: Int = CVAR_MEM_BUDGET + MEM_TAGS
comptime CVAR_KEEP: Float32 = -1  # the safety variables' default: keep what start-up chose


@fieldwise_init
struct CVarEntry(Copyable, Movable):
    var name: String
    var default: Float32
    var flag: Bool
    var help: String


def cvar_entry(index: Int) -> CVarEntry:
    if index == CVAR_DEBUG_DRAW:
        return CVarEntry("debug.draw", 0, True, "all world debug drawing")
    if index == CVAR_DEBUG_PLAYER:
        return CVarEntry("debug.player", 1, True, "player collision capsule, ground state and rays, ledge, ride, safe ring")
    if index == CVAR_DEBUG_ENEMIES:
        return CVarEntry("debug.enemies", 1, True, "enemy boxes and states, projectiles")
    if index == CVAR_DEBUG_BODIES:
        return CVarEntry("debug.bodies", 1, True, "physics bodies and their contact spheres")
    if index == CVAR_DEBUG_COLLISION:
        return CVarEntry("debug.collision", 0, True, "static collision and prop boxes")
    if index == CVAR_DEBUG_CHUNKS:
        return CVarEntry("debug.chunks", 0, True, "voxel chunk bounds, dirty ones red")
    if index == CVAR_DEBUG_LIGHTS:
        return CVarEntry("debug.lights", 0, True, "selected lights and their reach")
    if index == CVAR_DEBUG_CAMERA:
        return CVarEntry("debug.camera", 0, True, "camera target and boom")
    if index == CVAR_DEBUG_LABELS:
        return CVarEntry("debug.labels", 1, True, "text beside what is drawn")
    if index == CVAR_DEBUG_RANGE:
        return CVarEntry("debug.range", 40, False, "metres from the camera to draw")
    if index == CVAR_LOG_LEVEL:
        return CVarEntry("log.level", CVAR_KEEP, False, "log entries kept: 0 trace .. 5 fatal, 6 off; -1 keeps FLINT_LOG's")
    if index == CVAR_LOG_ECHO:
        return CVarEntry("log.echo", CVAR_KEEP, False, "log entries also printed, from this level up; -1 keeps warn")
    if index == CVAR_GPU_FENCE_MS:
        return CVarEntry("gpu.fence.ms", CVAR_KEEP, False, "milliseconds before a GPU frame counts as hung; -1 keeps 2000")
    if index == CVAR_GPU_HANG_LIMIT:
        return CVarEntry("gpu.hang.limit", CVAR_KEEP, False, "amdgpu hangs before moving to Vulkan; -1 keeps 3")
    if index == CVAR_MEM_OVERLAY:
        return CVarEntry("mem.overlay", 0, True, "the memory page: tags, pools, arenas (F4)")
    if index == CVAR_MEM_DUMP:
        return CVarEntry("mem.dump", 0, True, "write memory.json to the state folder once, then turn off")
    if index == CVAR_DEBUG_AREAS:
        return CVarEntry("debug.areas", 0, True, "the layer's fog, camera, audio and trigger areas")
    if index == CVAR_TERRAIN_GPU_MESH:
        return CVarEntry("terrain.gpu_mesh", 1, True, "mesh terrain on the GPU when a GPU backend draws (package 1.3)")
    if index == CVAR_TERRAIN_MESH_BUDGET:
        return CVarEntry("terrain.mesh_budget", 8, False, "dirty chunks remeshed per frame; the rest wait")
    if index == CVAR_DEBUG_CONTACTS:
        return CVarEntry("debug.physics.contacts", 0, True, "body contact points: terrain yellow, bodies magenta, static grey")
    if index == CVAR_DEBUG_NORMALS:
        return CVarEntry("debug.physics.normals", 0, True, "contact normals, out of what was touched")
    if index == CVAR_DEBUG_IMPULSES:
        return CVarEntry("debug.physics.impulses", 0, True, "contact normal impulses as lines, longer is harder")
    if index == CVAR_DEBUG_ISLANDS:
        return CVarEntry("debug.physics.islands", 0, True, "awake bodies coloured by the touching group they are in")
    if index == CVAR_DEBUG_COLOURS:
        return CVarEntry("debug.physics.colours", 0, True, "contacts coloured by a graph colouring (no colour twice on a body)")
    if index == CVAR_DEBUG_SLEEP:
        return CVarEntry("debug.physics.sleep", 0, True, "bodies asleep blue, awake green, with ticks at rest")
    if index == CVAR_DEBUG_AABBS:
        return CVarEntry("debug.physics.aabbs", 0, True, "bodies' world boxes, as the broadphase sees them")
    if index == CVAR_DEBUG_COM:
        return CVarEntry("debug.physics.com", 0, True, "centres of mass and principal axes of inertia")
    if index == CVAR_PHYSICS_SERIAL:
        return CVarEntry("physics.serial", 0, True, "solve every contact on one worker, in colour order (the same result; for checking the parallel path)")
    if index == CVAR_DEBUG_JOINTS:
        return CVarEntry("debug.physics.joints", 0, True, "joints white (broken red), motors orange to their target; hinge, slide and twist axes cyan")
    if index == CVAR_DEBUG_FORCES:
        return CVarEntry("debug.physics.forces", 0, True, "field volumes by target, water surfaces blue, ropes, bodies' field pushes")
    if index == CVAR_DEBUG_WIND:
        return CVarEntry("debug.physics.wind", 0, True, "the wind around the player as arrows (longer is faster), vorticles as spheres of their reach")
    if index == CVAR_DIG_PREVIEW:
        return CVarEntry("dig.preview", 1, True, "outline what the next punch would break (white), what would fall after it (orange) and what a tear would take (cyan)")
    if index == CVAR_TERRAIN_RESET:
        return CVarEntry("terrain.reset", 0, True, "rebuild this layer's terrain from its brushes, journal and wear cleared, once; not while recording")
    if index == CVAR_TERRAIN_RESET_HERE:
        return CVarEntry("terrain.reset_here", 0, False, "put the layer's own terrain back within this many metres of the player (journaled), once; not while recording")
    if index == CVAR_PARTICLES_GPU:
        return CVarEntry("particles.gpu", 1, True, "simulate and draw particles on the GPU when a GPU backend draws; off: the CPU's simpler particles (package 2.7)")
    if index == CVAR_PARTICLES_STATS:
        return CVarEntry("particles.stats", 0, True, "count GPU particle contacts and splatted pixels, and print the counters on the debug HUD")
    if index == CVAR_DEBUG_GROUND:
        return CVarEntry("debug.ground", 0, True, "loose ground: waiting cave-ins red with their ticks left, awake settle boxes yellow, supports green (broken red), noises, the shedding level")
    if index == CVAR_GROUND_DEMO:
        return CVarEntry("ground.demo", 0, True, "build a sand block, a soil shelf on a post and a timber-held ceiling ahead of the player (journaled), once; not while recording")
    if index == CVAR_DEBUG_FIELDS:
        return CVarEntry("debug.fields", 0, True, "fields: active blocks (red hot, blue wet, purple gas, green growing), burning cells orange, field areas, element states over what holds them, breath")
    if index == CVAR_FIELDS_DEMO:
        return CVarEntry("fields.demo", 0, True, "build a lit timber frame (posts, a plank roof, a stone block on it), magma under a seep, a gas pocket and a damp stone wall ahead of the player (journaled), once; not while recording")
    if index == CVAR_CAMERA_DITHER:
        return CVarEntry("camera.dither", 1, True, "thin out rock and props between the camera and the player around them (0: draw them solid, to compare)")
    if index == CVAR_SKIN_METHOD:
        return CVarEntry("skin.method", -1, False, "how skinned meshes deform: -1 as each asset's manifest says (linear blend when it does not), 0 linear blend, 1 dual quaternions, 2 centers of rotation")
    if index == CVAR_SKIN_GPU:
        return CVarEntry("skin.gpu", 1, True, "skin on the GPU when a GPU backend draws: the pose shown is one frame old (0: skin on the CPU, this frame's pose)")
    if index == CVAR_SKILLS_DEMO:
        return CVarEntry("skills.demo", 0, True, "unlock every traversal skill and build snow and ice to slide on, a dirt bank to burrow and a thin stone wall three metres right to smash ahead of the player (journaled), once; not while recording")
    if index == CVAR_FORMS_DEMO:
        return CVarEntry("forms.demo", 0, True, "unlock every form with full energy and build a stone wall to wall run along (right), a metal block to smash (ahead), a thin-roofed box to break through (left) and an updraft to glide up (further ahead) by the player (journaled; the updraft is not saved), once; not while recording")
    if index == CVAR_FX:
        return CVarEntry("fx.on", 1, True, "the effects library: decals, beams, swipes, flashes, dissolves, pickups, screen effects, ambient emitters, fire (package 2.13; 0: none of them)")
    if index == CVAR_FX_VIGNETTE:
        return CVarEntry("fx.vignette", 1, True, "comfort scale of the red vignette when the player is hurt, 0 to 1")
    if index == CVAR_FX_LOW_HEALTH:
        return CVarEntry("fx.low_health", 1, True, "comfort scale of the low-health pulse, 0 to 1")
    if index == CVAR_FX_SPEED_LINES:
        return CVarEntry("fx.speed_lines", 1, True, "comfort scale of the Dasher's speed lines, 0 to 1")
    if index == CVAR_FX_DROPLETS:
        return CVarEntry("fx.droplets", 1, True, "comfort scale of the drops on the lens after leaving water, 0 to 1")
    if index == CVAR_FX_DEMO:
        return CVarEntry("fx.demo", 0, True, "show every effect of the library around the player for a while (decals, a light beam, lightning, ambient emitters, a pickup, the screen effects), once; presentation only")
    if index == CVAR_DEBUG_FX:
        return CVarEntry("debug.fx", 0, True, "the effects library: decal boxes (green live, red refused), ambient emitter areas and their counts, the budget on the debug HUD")
    if index == CVAR_MECH_DEMO:
        return CVarEntry("mechanics.demo", 0, True, "level the ground ahead of the player and build the mechanics proving ground there: a lift (stand on it), a conveyor, a piston that crushes, a door that stops, a tank that floods and drains, a magnet wall with an iron staircase and a three-mirror beam puzzle that opens a gate (journaled, recorded as a dev record), once; not in scripted runs")
    if index == CVAR_DEBUG_MECH:
        return CVarEntry("debug.mechanics", 0, True, "movers (box, path, blocked), conveyor areas and their direction, magnets (reach, what they hold), pools (level), beam paths and receivers, and the signals on the debug HUD")
    if index == CVAR_LOGIC_DEMO:
        return CVarEntry("logic.demo", 0, True, "level the ground ahead of the player and build the gameplay logic proving ground there: a checkpoint pad, a door that opens while the player stands at it, a lever (E) that opens a gate, a trigger seal, and a locked arena with three cores and two guards (journaled, recorded as a dev record), once; not in scripted runs")
    if index >= CVAR_MEM_BUDGET and index < CVAR_COUNT:
        var tag = index - CVAR_MEM_BUDGET
        return CVarEntry("mem.budget." + mem_tag_key(tag), default_budget_mib(tag), False, "MiB the " + mem_tag_key(tag) + " memory tag may hold; 0 = no budget")
    return CVarEntry("", 0, False, "")


def show_value(value: Float32) -> String:
    """A whole number without its decimals, otherwise as Float32 prints."""
    if not isfinite(value):
        return String(value)
    if abs(Float64(value)) <= 1.0e15:
        var iv = Int(value)
        if value == Float32(iv):
            return String(iv)
    return String(value)


def parse_value(text: String) -> Optional[Float32]:
    try:
        var v = Float32(Float64(text))
        if not isfinite(v):
            return None
        return v
    except:
        return None


comptime CVAR_TYPE_BOOL: Int = 0
comptime CVAR_TYPE_INT: Int = 1
comptime CVAR_TYPE_FLOAT: Int = 2
comptime CVAR_TYPE_STRING: Int = 3

comptime CVAR_FLAG_NONE: UInt32 = 0
comptime CVAR_FLAG_ARCHIVE: UInt32 = 1 << 0
comptime CVAR_FLAG_USER_SETTING: UInt32 = 1 << 1
comptime CVAR_FLAG_RENDERER: UInt32 = 1 << 2
comptime CVAR_FLAG_CHEAT: UInt32 = 1 << 3
comptime CVAR_FLAG_READONLY: UInt32 = 1 << 4
comptime CVAR_FLAG_DEV: UInt32 = 1 << 5


@fieldwise_init
struct CVarHandle(Copyable, ImplicitlyCopyable, Movable):
    """O(1) typed handle into `CVarRegistry`."""
    var index: Int

    @always_inline
    def valid(self) -> Bool:
        return self.index >= 0


@fieldwise_init
struct CVarMeta(Copyable, Movable):
    """Metadata for a single typed CVar entry in `CVarRegistry`."""
    var name: String
    var kind: Int
    var flags: UInt32
    var default_f32: Float32
    var default_i64: Int64
    var default_str: String
    var min_val: Float64
    var max_val: Float64
    var has_bounds: Bool
    var help: String


comptime ConCommandFn = def(List[String], Pointer[CVarRegistry, MutAnyOrigin]) thin -> String


@fieldwise_init
struct ConCommand(Copyable, Movable):
    """Registered console command executable from `DevConsole` or scripts."""
    var name: String
    var help: String
    var flags: UInt32
    var handler: ConCommandFn


def _default_builtin_flags(index: Int, name: String) -> UInt32:
    var flags = CVAR_FLAG_DEV
    if (
        name.startswith("debug.")
        or name.startswith("fx.")
        or name.startswith("terrain.")
        or name.startswith("particles.")
        or name.startswith("skin.")
        or name.startswith("camera.")
        or name.startswith("gpu.")
    ):
        flags |= CVAR_FLAG_RENDERER
    if name.startswith("mem.budget."):
        flags |= CVAR_FLAG_ARCHIVE
    return flags


def _parse_bool_text(text: String) -> Tuple[Bool, Bool]:
    var lo = String(text.strip()).lower()
    if lo == "1" or lo == "true" or lo == "on" or lo == "yes":
        return (True, True)
    if lo == "0" or lo == "false" or lo == "off" or lo == "no":
        return (True, False)
    return (False, False)


def _parse_int_text(text: String) -> Tuple[Bool, Int64]:
    var s = String(text.strip())
    if s.byte_length() == 0:
        return (False, Int64(0))
    try:
        return (True, Int64(Int(s)))
    except:
        var fv = parse_value(s)
        if fv:
            return (True, Int64(Int(fv.value())))
        return (False, Int64(0))


def _cmd_save_cvars(args: List[String], cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Path-bound `save_cvars [path]` `ConCommand` persisting `CVAR_FLAG_ARCHIVE` CVars (#026)."""
    ref reg = cv_ptr[unsafe_offset=0]
    var target = (
        args[0]
        if (len(args) > 0 and args[0].byte_length() > 0)
        else (reg.archive_path if reg.archive_path.byte_length() > 0 else String("cvars.cfg"))
    )
    if reg.save_archive(target):
        return "saved archived cvars -> " + target
    return "failed to save archived cvars -> " + target


def _cmd_load_cvars(args: List[String], cv_ptr: Pointer[CVarRegistry, MutAnyOrigin]) -> String:
    """Path-bound `load_cvars [path]` `ConCommand` loading `CVAR_FLAG_ARCHIVE` CVars (#026)."""
    ref reg = cv_ptr[unsafe_offset=0]
    var target = (
        args[0]
        if (len(args) > 0 and args[0].byte_length() > 0)
        else (reg.archive_path if reg.archive_path.byte_length() > 0 else String("cvars.cfg"))
    )
    var n = reg.load_archive(target)
    return "loaded " + String(n) + " archived cvars <- " + target


struct CVarRegistry(Resource, Copyable, Movable):
    """Unified typed ECS `Resource` CVar & `ConCommand` registry (`Bool`/`Int`/`Float32`/`String`).

    Supports `CVarFlags` (`ARCHIVE`, `USER_SETTING`, `RENDERER`, `CHEAT`, `READONLY`, `DEV`),
    min/max clamping, monotonic dirty epochs, O(1) `CVarHandle` lookups, and O(1) name resolution.
    Backward-compatible with the legacy `ConsoleVars` API (which is now a direct alias).
    """
    comptime RESOURCE_ID: UInt64 = _cvar_hash64("flint.core.CVarRegistry")

    var values: List[Float32]
    var int_values: List[Int64]
    var str_values: List[String]
    var metas: List[CVarMeta]
    var dirty_epochs: List[UInt64]
    var global_epoch: UInt64
    var cheats_enabled: Bool
    var archive_path: String
    var _name_to_idx: Dict[String, Int]
    var commands: List[ConCommand]
    var _cmd_to_idx: Dict[String, Int]

    def __init__(out self):
        self.values = List[Float32](capacity=CVAR_COUNT + 32)
        self.int_values = List[Int64](capacity=CVAR_COUNT + 32)
        self.str_values = List[String](capacity=CVAR_COUNT + 32)
        self.metas = List[CVarMeta](capacity=CVAR_COUNT + 32)
        self.dirty_epochs = List[UInt64](capacity=CVAR_COUNT + 32)
        self.global_epoch = UInt64(1)
        self.cheats_enabled = False
        self.archive_path = String("cvars.cfg")
        self._name_to_idx = Dict[String, Int]()
        self.commands = List[ConCommand]()
        self._cmd_to_idx = Dict[String, Int]()
        for index in range(CVAR_COUNT):
            var e = cvar_entry(index)
            var kind = CVAR_TYPE_BOOL if e.flag else CVAR_TYPE_FLOAT
            var v = (Float32(1.0) if e.default != 0 else Float32(0.0)) if e.flag else e.default
            var iv = Int64(1 if v != 0 else 0) if e.flag else Int64(Int(v) if isfinite(v) else 0)
            var flags = _default_builtin_flags(index, e.name)
            var has_b = e.flag
            var lo = 0.0 if e.flag else -1.0e30
            var hi = 1.0 if e.flag else 1.0e30
            if index == CVAR_DEBUG_RANGE:
                has_b = True
                lo = 0.0
                hi = 200.0
            elif index == CVAR_TERRAIN_MESH_BUDGET:
                has_b = True
                lo = 1.0
                hi = 64.0
            self.values.append(v)
            self.int_values.append(iv)
            self.str_values.append(show_value(v))
            self.metas.append(CVarMeta(e.name, kind, flags, v, iv, show_value(v), lo, hi, has_b, e.help))
            self.dirty_epochs.append(UInt64(0))
            if e.name.byte_length() > 0:
                self._name_to_idx[e.name] = index

    def __init__(out self, *, copy: Self):
        self.values = copy.values.copy()
        self.int_values = copy.int_values.copy()
        self.str_values = copy.str_values.copy()
        self.metas = copy.metas.copy()
        self.dirty_epochs = copy.dirty_epochs.copy()
        self.global_epoch = copy.global_epoch
        self.cheats_enabled = copy.cheats_enabled
        self.archive_path = copy.archive_path
        self._name_to_idx = copy._name_to_idx.copy()
        self.commands = copy.commands.copy()
        self._cmd_to_idx = copy._cmd_to_idx.copy()

    def register_archive_commands(mut self, path: String = "cvars.cfg"):
        """Binds `self.archive_path` and registers path-bound `save_cvars` / `load_cvars` `ConCommand`s (#026)."""
        self.archive_path = path if path.byte_length() > 0 else String("cvars.cfg")
        _ = self.register_command(
            "save_cvars",
            "save archived CVars to " + self.archive_path + " (or explicit path)",
            _cmd_save_cvars,
        )
        _ = self.register_command(
            "load_cvars",
            "load archived CVars from " + self.archive_path + " (or explicit path)",
            _cmd_load_cvars,
        )

    def count(self) -> Int:
        return len(self.values)

    def entry(self, index: Int) -> CVarEntry:
        if index < 0 or index >= len(self.metas):
            return CVarEntry("", 0, False, "")
        ref m = self.metas[index]
        return CVarEntry(m.name, m.default_f32, m.kind == CVAR_TYPE_BOOL, m.help)

    def meta(self, index: Int) -> CVarMeta:
        if index < 0 or index >= len(self.metas):
            return CVarMeta("", CVAR_TYPE_FLOAT, CVAR_FLAG_NONE, 0, 0, "", 0.0, 0.0, False, "")
        return self.metas[index].copy()

    def slider_bounds(self, index: Int) -> Tuple[Float32, Float32, Float32]:
        """Returns `(min_val, max_val, step)` derived directly from `CVarMeta`."""
        if index < 0 or index >= len(self.metas):
            return (Float32(0.0), Float32(1.0), Float32(1.0))
        ref m = self.metas[index]
        if m.kind == CVAR_TYPE_BOOL:
            return (Float32(0.0), Float32(1.0), Float32(1.0))
        var lo = Float32(m.min_val) if m.has_bounds else Float32(0.0)
        var hi = Float32(m.max_val) if m.has_bounds else max(Float32(100.0), abs(m.default_f32) * Float32(2.0) + Float32(1.0))
        var step = Float32(1.0)
        if index == CVAR_DEBUG_RANGE:
            step = Float32(5.0)
        elif m.kind == CVAR_TYPE_INT:
            var span = hi - lo
            step = Float32(256.0) if span >= Float32(1024.0) else Float32(1.0)
        else:
            var span = hi - lo
            if span <= Float32(2.0):
                step = Float32(0.05)
            elif span <= Float32(16.0):
                step = Float32(0.25)
            elif span >= Float32(100.0):
                step = Float32(5.0)
        return (lo, hi, step)

    def interactive_slider_indices(self) -> List[Int]:
        """Canonical ordered CVar indices exposed to interactive dev overlays."""
        var out = List[Int](capacity=16)
        out.append(CVAR_DEBUG_DRAW)
        out.append(CVAR_DEBUG_RANGE)
        out.append(CVAR_TERRAIN_GPU_MESH)
        out.append(CVAR_TERRAIN_MESH_BUDGET)
        out.append(CVAR_PARTICLES_GPU)
        out.append(CVAR_SKIN_GPU)
        out.append(CVAR_FX_SPEED_LINES)
        for i in range(CVAR_COUNT, len(self.metas)):
            ref m = self.metas[i]
            if (m.flags & CVAR_FLAG_RENDERER) != 0 and (m.flags & CVAR_FLAG_READONLY) == 0:
                if m.kind != CVAR_TYPE_STRING:
                    out.append(i)
        return out^

    def find(self, name: String) -> Int:
        """O(1) hash lookup by CVar name; returns -1 if unregistered."""
        var hit = self._name_to_idx.get(name)
        if hit:
            return hit.value()
        return -1

    def find_handle(self, name: String) -> CVarHandle:
        return CVarHandle(self.find(name))

    def _register_typed(
        mut self,
        name: String,
        kind: Int,
        default_f32: Float32,
        default_i64: Int64,
        default_str: String,
        min_val: Float64,
        max_val: Float64,
        has_bounds: Bool,
        flags: UInt32,
        help: String,
    ) -> CVarHandle:
        # Enforce single-owner persistence (#026): `CVAR_FLAG_USER_SETTING` belongs exclusively to
        # `settings.json` — strip `CVAR_FLAG_ARCHIVE` so stale `cvars.cfg` never overwrites it.
        var eff_flags = flags
        if (eff_flags & CVAR_FLAG_USER_SETTING) != 0:
            eff_flags &= ~CVAR_FLAG_ARCHIVE
        var existing = self.find(name)
        if existing >= 0:
            # Merge flags/bounds if re-registered with richer metadata
            self.metas[existing].flags |= eff_flags
            if (self.metas[existing].flags & CVAR_FLAG_USER_SETTING) != 0:
                self.metas[existing].flags &= ~CVAR_FLAG_ARCHIVE
            if has_bounds and not self.metas[existing].has_bounds:
                self.metas[existing].min_val = min(min_val, max_val)
                self.metas[existing].max_val = max(min_val, max_val)
                self.metas[existing].has_bounds = True
            return CVarHandle(existing)
        var idx = len(self.values)
        var lo = min(min_val, max_val)
        var hi = max(min_val, max_val)
        var fval = default_f32
        var ival = default_i64
        var sval = default_str
        if kind == CVAR_TYPE_BOOL:
            fval = Float32(1.0) if (default_i64 != 0 or default_f32 != 0) else Float32(0.0)
            ival = Int64(1) if fval != 0 else Int64(0)
            sval = String("1") if ival != 0 else String("0")
        elif kind == CVAR_TYPE_INT:
            if has_bounds:
                ival = Int64(max(Int(lo), min(Int(hi), Int(ival))))
            fval = Float32(ival)
            sval = String(ival)
        elif kind == CVAR_TYPE_FLOAT:
            if not isfinite(fval):
                fval = Float32(0.0)
            if has_bounds:
                fval = Float32(max(lo, min(hi, Float64(fval))))
            ival = Int64(Int(fval))
            sval = show_value(fval)
        self.values.append(fval)
        self.int_values.append(ival)
        self.str_values.append(sval)
        self.metas.append(CVarMeta(name, kind, eff_flags, fval, ival, sval, lo, hi, has_bounds, help))
        self.dirty_epochs.append(UInt64(0))
        if name.byte_length() > 0:
            self._name_to_idx[name] = idx
        return CVarHandle(idx)

    def register_bool(
        mut self,
        name: String,
        default: Bool = False,
        flags: UInt32 = CVAR_FLAG_DEV,
        help: String = "",
    ) -> CVarHandle:
        return self._register_typed(
            name,
            CVAR_TYPE_BOOL,
            Float32(1.0) if default else Float32(0.0),
            Int64(1) if default else Int64(0),
            "1" if default else "0",
            0.0,
            1.0,
            True,
            flags,
            help,
        )

    def register_int(
        mut self,
        name: String,
        default: Int = 0,
        min_val: Int = -2147483648,
        max_val: Int = 2147483647,
        flags: UInt32 = CVAR_FLAG_DEV,
        help: String = "",
    ) -> CVarHandle:
        return self._register_typed(
            name,
            CVAR_TYPE_INT,
            Float32(default),
            Int64(default),
            String(default),
            Float64(min_val),
            Float64(max_val),
            True,
            flags,
            help,
        )

    def register_float(
        mut self,
        name: String,
        default: Float32 = 0.0,
        min_val: Float32 = Float32(-1.0e30),
        max_val: Float32 = Float32(1.0e30),
        flags: UInt32 = CVAR_FLAG_DEV,
        help: String = "",
        has_bounds: Bool = True,
    ) -> CVarHandle:
        return self._register_typed(
            name,
            CVAR_TYPE_FLOAT,
            default,
            Int64(Int(default) if isfinite(default) else 0),
            show_value(default),
            Float64(min_val),
            Float64(max_val),
            has_bounds,
            flags,
            help,
        )

    def register_string(
        mut self,
        name: String,
        default: String = "",
        flags: UInt32 = CVAR_FLAG_DEV,
        help: String = "",
    ) -> CVarHandle:
        return self._register_typed(
            name,
            CVAR_TYPE_STRING,
            Float32(0.0),
            Int64(0),
            default,
            0.0,
            0.0,
            False,
            flags,
            help,
        )

    def register_cvar(
        mut self,
        name: String,
        default: Float32 = 0.0,
        flag: Bool = False,
        help: String = "",
        flags: UInt32 = CVAR_FLAG_DEV,
    ) -> Int:
        """Backward-compatible dynamic CVar registration returning its dense index."""
        if flag:
            return self.register_bool(name, default != 0, flags, help).index
        return self.register_float(name, default, Float32(-1.0e30), Float32(1.0e30), flags, help, has_bounds=False).index

    def register_command(
        mut self,
        name: String,
        help: String,
        handler: ConCommandFn,
        flags: UInt32 = CVAR_FLAG_NONE,
    ) -> Int:
        var existing = self.find_command(name)
        if existing >= 0:
            self.commands[existing] = ConCommand(name, help, flags, handler)
            return existing
        var idx = len(self.commands)
        self.commands.append(ConCommand(name, help, flags, handler))
        self._cmd_to_idx[name] = idx
        return idx

    def find_command(self, name: String) -> Int:
        var hit = self._cmd_to_idx.get(name)
        if hit:
            return hit.value()
        return -1

    def exec_command(mut self, name: String, args: List[String]) -> Tuple[Bool, String]:
        var idx = self.find_command(name)
        if idx < 0:
            return (False, "")
        if (self.commands[idx].flags & CVAR_FLAG_CHEAT) != 0 and not self.cheats_enabled:
            return (True, "cheat command blocked: " + name + " (enable cheats first)")
        var fn_ptr = self.commands[idx].handler
        var self_ptr = Pointer[CVarRegistry, MutAnyOrigin](unsafe_from_address=Int(Pointer(to=self)))
        var msg = fn_ptr(args, self_ptr)
        return (True, msg^)

    def _can_write(self, index: Int, force: Bool) -> Bool:
        if index < 0 or index >= len(self.metas):
            return False
        if force:
            return True
        var fl = self.metas[index].flags
        if (fl & CVAR_FLAG_READONLY) != 0:
            return False
        if (fl & CVAR_FLAG_CHEAT) != 0 and not self.cheats_enabled:
            return False
        return True

    def _mark_dirty(mut self, index: Int):
        self.global_epoch += UInt64(1)
        self.dirty_epochs[index] = self.global_epoch

    @always_inline
    def dirty_epoch(self, h: CVarHandle) -> UInt64:
        if h.index < 0 or h.index >= len(self.dirty_epochs):
            return UInt64(0)
        return self.dirty_epochs[h.index]

    @always_inline
    def is_dirty_since(self, h: CVarHandle, since_epoch: UInt64) -> Bool:
        return self.dirty_epoch(h) > since_epoch

    def has_dirty_archive_since(self, since_epoch: UInt64) -> Bool:
        """Returns True if any writable non-user-setting `CVAR_FLAG_ARCHIVE` CVar was mutated after `since_epoch` (#026)."""
        if self.global_epoch <= since_epoch:
            return False
        for index in range(len(self.metas)):
            var fl = self.metas[index].flags
            if (
                (fl & CVAR_FLAG_ARCHIVE) != 0
                and (fl & CVAR_FLAG_USER_SETTING) == 0
                and (fl & CVAR_FLAG_READONLY) == 0
            ):
                if self.dirty_epochs[index] > since_epoch:
                    return True
        return False

    def has_dirty_user_setting_since(self, since_epoch: UInt64) -> Bool:
        """Returns True if any writable `CVAR_FLAG_USER_SETTING` CVar was mutated after `since_epoch` (#026)."""
        if self.global_epoch <= since_epoch:
            return False
        for index in range(len(self.metas)):
            var fl = self.metas[index].flags
            if (fl & CVAR_FLAG_USER_SETTING) != 0 and (fl & CVAR_FLAG_READONLY) == 0:
                if self.dirty_epochs[index] > since_epoch:
                    return True
        return False

    # ---- O(1) Typed Getters ----

    @always_inline
    def get_bool(self, h: CVarHandle) -> Bool:
        if h.index < 0 or h.index >= len(self.values):
            return False
        return self.values[h.index] != 0

    @always_inline
    def get_int(self, h: CVarHandle) -> Int:
        if h.index < 0 or h.index >= len(self.int_values):
            return 0
        return Int(self.int_values[h.index])

    @always_inline
    def get_float(self, h: CVarHandle) -> Float32:
        if h.index < 0 or h.index >= len(self.values):
            return Float32(0.0)
        return self.values[h.index]

    def get_string(self, h: CVarHandle) -> String:
        if h.index < 0 or h.index >= len(self.str_values):
            return ""
        return self.str_values[h.index]

    # ---- O(1) Typed Setters with Bounds, Flags & Dirty Epochs ----

    def set_bool(mut self, h: CVarHandle, value: Bool, force: Bool = False) -> Bool:
        var idx = h.index
        if not self._can_write(idx, force):
            return False
        var fv = Float32(1.0) if value else Float32(0.0)
        var iv = Int64(1) if value else Int64(0)
        var sv = String("1") if value else String("0")
        if self.values[idx] != fv or self.int_values[idx] != iv:
            self.values[idx] = fv
            self.int_values[idx] = iv
            self.str_values[idx] = sv
            self._mark_dirty(idx)
        return True

    def set_int(mut self, h: CVarHandle, value: Int, force: Bool = False) -> Bool:
        var idx = h.index
        if not self._can_write(idx, force):
            return False
        var v = value
        if self.metas[idx].kind == CVAR_TYPE_BOOL:
            return self.set_bool(h, v != 0, force)
        if self.metas[idx].has_bounds:
            var lo = Int(self.metas[idx].min_val)
            var hi = Int(self.metas[idx].max_val)
            v = max(lo, min(hi, v))
        var iv = Int64(v)
        var fv = Float32(v)
        if self.int_values[idx] != iv or self.values[idx] != fv:
            self.int_values[idx] = iv
            self.values[idx] = fv
            self.str_values[idx] = String(v)
            self._mark_dirty(idx)
        return True

    def set_float(mut self, h: CVarHandle, value: Float32, force: Bool = False) -> Bool:
        var idx = h.index
        if not self._can_write(idx, force) or not isfinite(value):
            return False
        if self.metas[idx].kind == CVAR_TYPE_BOOL:
            return self.set_bool(h, value != 0, force)
        if self.metas[idx].kind == CVAR_TYPE_INT:
            return self.set_int(h, Int(value), force)
        var v = value
        if self.metas[idx].has_bounds:
            v = Float32(max(self.metas[idx].min_val, min(self.metas[idx].max_val, Float64(v))))
        if self.values[idx] != v:
            self.values[idx] = v
            self.int_values[idx] = Int64(Int(v) if abs(Float64(v)) <= 1.0e15 else 0)
            self.str_values[idx] = show_value(v)
            self._mark_dirty(idx)
        return True

    def set_string(mut self, h: CVarHandle, value: String, force: Bool = False) -> Bool:
        var idx = h.index
        if not self._can_write(idx, force):
            return False
        if self.metas[idx].kind != CVAR_TYPE_STRING:
            var r = self.set_from_text(idx, value, force)
            return r[0]
        if self.str_values[idx] != value:
            self.str_values[idx] = value
            self._mark_dirty(idx)
        return True

    def set_from_text(mut self, index: Int, raw_text: String, force: Bool = False) -> Tuple[Bool, String]:
        if index < 0 or index >= len(self.metas):
            return (False, "unknown cvar")
        if not force:
            if (self.metas[index].flags & CVAR_FLAG_READONLY) != 0:
                return (False, self.metas[index].name + " is read-only")
            if (self.metas[index].flags & CVAR_FLAG_CHEAT) != 0 and not self.cheats_enabled:
                return (False, self.metas[index].name + " is cheat-protected")
        var kind = self.metas[index].kind
        var h = CVarHandle(index)
        if kind == CVAR_TYPE_STRING:
            _ = self.set_string(h, raw_text, force)
            return (True, self.describe(index))
        if kind == CVAR_TYPE_BOOL:
            var bp = _parse_bool_text(raw_text)
            if bp[0]:
                _ = self.set_bool(h, bp[1], force)
                return (True, self.describe(index))
            var fv = parse_value(raw_text)
            if fv:
                _ = self.set_bool(h, fv.value() != 0, force)
                return (True, self.describe(index))
            return (False, "not a boolean: " + raw_text)
        if kind == CVAR_TYPE_INT:
            var ip = _parse_int_text(raw_text)
            if not ip[0]:
                return (False, "not an integer: " + raw_text)
            _ = self.set_int(h, Int(ip[1]), force)
            return (True, self.describe(index))
        var fv = parse_value(raw_text)
        if fv is None:
            return (False, "not a number: " + raw_text)
        _ = self.set_float(h, fv.value(), force)
        return (True, self.describe(index))

    def reset_to_default(mut self, h: CVarHandle, force: Bool = False) -> Bool:
        var idx = h.index
        if not self._can_write(idx, force):
            return False
        var k = self.metas[idx].kind
        if k == CVAR_TYPE_BOOL:
            return self.set_bool(h, self.metas[idx].default_i64 != 0, force)
        if k == CVAR_TYPE_INT:
            return self.set_int(h, Int(self.metas[idx].default_i64), force)
        if k == CVAR_TYPE_STRING:
            var dval = self.metas[idx].default_str
            return self.set_string(h, dval, force)
        return self.set_float(h, self.metas[idx].default_f32, force)

    # ---- Legacy ConsoleVars-compatible API (zero caller breakage) ----

    @always_inline
    def get(self, index: Int) -> Float32:
        if index < 0 or index >= len(self.values):
            return Float32(0.0)
        return self.values[index]

    @always_inline
    def on(self, index: Int) -> Bool:
        if index < 0 or index >= len(self.values):
            return False
        return self.values[index] != 0

    def set(mut self, index: Int, value: Float32):
        _ = self.set_float(CVarHandle(index), value)

    def get_by_name(self, name: String, default: Float32 = 0.0) -> Float32:
        var idx = self.find(name)
        if idx < 0:
            return default
        return self.get(idx)

    def set_by_name(mut self, name: String, value: Float32) -> Bool:
        var idx = self.find(name)
        if idx < 0:
            return False
        return self.set_float(CVarHandle(idx), value)

    def is_dynamic(self, index: Int) -> Bool:
        return index >= CVAR_COUNT and index < len(self.values)

    def describe(self, index: Int) -> String:
        if index < 0 or index >= len(self.metas):
            return ""
        ref m = self.metas[index]
        if m.kind == CVAR_TYPE_STRING:
            return m.name + " = \"" + self.str_values[index] + "\""
        if m.kind == CVAR_TYPE_INT:
            return m.name + " = " + String(self.int_values[index])
        return m.name + " = " + show_value(self.values[index])

    def text(self) -> String:
        """Every variable, one `name = value` line each, as a crash report lists them."""
        var out = String()
        for index in range(len(self.values)):
            out += self.describe(index) + "\n"
        return out^

    def apply(mut self, text: String) -> Int:
        """Set variables from `name=value,name=value`. Returns how many it set;
        an unknown name or a bad value is reported and skipped."""
        var applied = 0
        for part in text.split(","):
            var item = String(String(part).strip())
            if item.byte_length() == 0:
                continue
            var eq = item.find("=").or_else(-1)
            if eq < 0:
                var index = self.find(item)
                if index < 0:
                    print("CVAR_UNKNOWN " + item)
                    continue
                if self.metas[index].kind != CVAR_TYPE_BOOL:
                    print("CVAR_NEEDS_VALUE " + item)
                    continue
                if self.set_bool(CVarHandle(index), True):
                    applied += 1
                continue
            var name = String(String(item[byte=0:eq]).strip())
            var val_str = String(String(item[byte=eq + 1:]).strip())
            var index = self.find(name)
            if index < 0:
                print("CVAR_UNKNOWN " + name)
                continue
            var res = self.set_from_text(index, val_str)
            if not res[0]:
                print("CVAR_BAD_VALUE " + item)
                continue
            applied += 1
        return applied

    def apply_env(mut self, env_name: String = "FLINT_CVARS") -> Int:
        """Reads `getenv(env_name)` (default `FLINT_CVARS`) and applies comma-separated
        `name=value` or boolean flag overrides onto this registry. Returns applied count."""
        var raw = env_now(env_name)
        if raw.byte_length() == 0:
            return 0
        return self.apply(raw)

    def save_archive(self, path: String = "cvars.cfg") -> Bool:
        """Persists all `CVAR_FLAG_ARCHIVE` CVars cleanly to `path` (default `cvars.cfg`) via atomic write."""
        if path.byte_length() == 0:
            return False
        var out = String("# Flint Engine CVar archive (CVAR_FLAG_ARCHIVE)\n")
        for index in range(len(self.metas)):
            ref m = self.metas[index]
            if (
                (m.flags & CVAR_FLAG_ARCHIVE) == 0
                or (m.flags & CVAR_FLAG_USER_SETTING) != 0
                or (m.flags & CVAR_FLAG_READONLY) != 0
            ):
                continue
            if m.name.byte_length() == 0:
                continue
            if m.kind == CVAR_TYPE_STRING:
                out += m.name + " = \"" + _escape_archive_str(self.str_values[index]) + "\"\n"
            elif m.kind == CVAR_TYPE_BOOL:
                out += m.name + " = " + ("1" if self.values[index] != 0 else "0") + "\n"
            elif m.kind == CVAR_TYPE_INT:
                out += m.name + " = " + String(self.int_values[index]) + "\n"
            else:
                out += m.name + " = " + show_value(self.values[index]) + "\n"
        var sb = out.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        return write_file_durable(path, buf)

    def load_archive(mut self, path: String = "cvars.cfg") -> Int:
        """Loads persisted CVars from `path` (default `cvars.cfg`), skipping comments and unknown keys.
        Returns the number of CVars successfully applied."""
        if path.byte_length() == 0:
            return 0
        var raw = read_bytes(path)
        if len(raw) == 0:
            return 0
        var content = String(unsafe_from_utf8=raw)
        var loaded = 0
        for raw_line in content.split("\n"):
            var line = String(String(raw_line).strip())
            if line.byte_length() == 0:
                continue
            if line.startswith("#") or line.startswith("//") or line.startswith(";"):
                continue
            var eq = line.find("=").or_else(-1)
            var name: String
            var val_str: String
            if eq >= 0:
                name = String(String(line[byte=0:eq]).strip())
                val_str = String(String(line[byte=eq + 1:]).strip())
            else:
                var sp = line.find(" ").or_else(-1)
                if sp <= 0:
                    continue
                name = String(String(line[byte=0:sp]).strip())
                val_str = String(String(line[byte=sp + 1:]).strip())
            if name.byte_length() == 0:
                continue
            var index = self.find(name)
            if index < 0:
                continue
            if (self.metas[index].flags & (CVAR_FLAG_READONLY | CVAR_FLAG_USER_SETTING)) != 0:
                continue
            var unquoted = _unquote_archive_val(val_str)
            var res = self.set_from_text(index, unquoted)
            if res[0]:
                loaded += 1
        return loaded


def _escape_archive_str(text: String) -> String:
    var b = text.as_bytes()
    var out = List[UInt8](capacity=len(b) + 8)
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(92) or c == UInt8(34):  # '\\' or '"'
            out.append(UInt8(92))
            out.append(c)
        elif c == UInt8(10):
            out.append(UInt8(92))
            out.append(UInt8(110))
        elif c == UInt8(13):
            out.append(UInt8(92))
            out.append(UInt8(114))
        else:
            out.append(c)
    return String(unsafe_from_utf8=out)


def _unquote_archive_val(text: String) -> String:
    var b = text.as_bytes()
    var n = len(b)
    if n >= 2 and b[0] == UInt8(34) and b[n - 1] == UInt8(34):
        var out = List[UInt8](capacity=n - 2)
        var i = 1
        while i < n - 1:
            if b[i] == UInt8(92) and i + 1 < n - 1:
                var nxt = b[i + 1]
                if nxt == UInt8(110):
                    out.append(UInt8(10))
                elif nxt == UInt8(114):
                    out.append(UInt8(13))
                else:
                    out.append(nxt)
                i += 2
            else:
                out.append(b[i])
                i += 1
        return String(unsafe_from_utf8=out)
    return text


comptime ConsoleVars = CVarRegistry
