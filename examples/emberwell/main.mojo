"""Emberwell: a small side-scrolling cave action-platformer on the Flint v5 spine.

A lantern-headed wanderer drops from the meadow into the caverns below, fights its way
past crawlers, drifters and the Warden, and rekindles the Emberwell shrine.

  - `EngineApp` + `WindowPlugin` + `InputPlugin` (`InputMap`) + `RenderPlugin` (tier 0 CPU canvas)
  - Tile collision, coyote time, jump buffering, wall slide / wall jump, dash, three-way slash
    with pogo, ember meter + focus heal, bench checkpoint, three enemy kinds
  - `TweakPanel` (F6): movement, combat, camera and mood values, saved to
    `build/emberwell_tweaks.cfg`

Controls: A/D or arrows move, Space/Z jump, X/J slash (hold up/down to aim), C/K/Shift dash,
V hold to mend, W/Up rest at a bench, R respawn, Esc quit.
`--shots [--out file.png]` plays a short scripted run headless and writes one PNG.
"""
from std.math import abs, max, min, sin
from std.sys import argv
from flint.app import (
    AppConfig,
    EngineApp,
    FrameTime,
    Resource,
    Resources,
    STAGE_LAST,
    STAGE_PRE_UPDATE,
    STAGE_UPDATE,
)
from flint.app.window_plugin import WindowPlugin, WindowStateResource
from flint.assets.image import write_png
from flint.core.jobs import JobPool
from flint.devtools.tweaks import TweakPanel, fill_round_rect
from flint.ecs import ParallelCommands, World, comp_hash64
from flint.input.input_map import ACTION_BOOL, InputContext, InputMap
from flint.input.plugin import InputPlugin, InputStateResource
from flint.platform.kms import on_virtual_console
from flint.platform.os import env_flag, env_value, get_time, make_dirs, parent_directory
from flint.render.plugin import RenderPlugin
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.render.simd_canvas import SimdCanvas
from flint.scene import TransformPlugin

comptime TILE: Int = 40
comptime MAP_W: Int = 96
comptime MAP_H: Int = 32
comptime T_EMPTY: Int = 0
comptime T_ROCK: Int = 1
comptime T_SPIKE: Int = 2

comptime FOE_CRAWLER: Int = 0
comptime FOE_FLYER: Int = 1
comptime FOE_WARDEN: Int = 2

comptime PW: Float32 = 22.0
comptime PH: Float32 = 38.0
comptime MAX_HP: Int = 5
comptime MAX_EMBER: Int = 9
comptime HEAL_COST: Int = 3
comptime SHOT_FRAMES: Int = 200


@fieldwise_init
struct Foe(Copyable, ImplicitlyCopyable, Movable):
    var kind: Int
    var x: Float32
    var y: Float32
    var w: Float32
    var h: Float32
    var vx: Float32
    var vy: Float32
    var dir: Float32
    var hp: Int
    var mode: Int
    var timer: Float32
    var flash: Float32
    var hit_swing: Int
    var home_x: Float32
    var home_y: Float32
    var alive: Bool


@fieldwise_init
struct Mote(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var vx: Float32
    var vy: Float32
    var life: Float32
    var color: UInt32
    var size: Float32


@fieldwise_init
struct Shard(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var vy: Float32
    var taken: Bool


@fieldwise_init
struct View(Copyable, ImplicitlyCopyable, Movable):
    var cam_x: Float32
    var cam_y: Float32
    var s: Float32


@fieldwise_init
struct Pad(Copyable, ImplicitlyCopyable, Movable):
    """One frame of player intent."""
    var ax: Float32
    var up: Bool
    var down: Bool
    var jump_down: Bool
    var jump_pressed: Bool
    var slash_pressed: Bool
    var dash_pressed: Bool
    var heal_down: Bool
    var rest_pressed: Bool


# ---------------------------------------------------------------------------
# Level
# ---------------------------------------------------------------------------

def _set_block(mut tiles: List[Int], x: Int, y: Int, w: Int, h: Int, value: Int):
    for ty in range(max(0, y), min(MAP_H, y + h)):
        for tx in range(max(0, x), min(MAP_W, x + w)):
            tiles[ty * MAP_W + tx] = value


def _build_level() -> List[Int]:
    var tiles = List[Int](length=MAP_W * MAP_H, fill=T_ROCK)
    # Entry shaft from the meadow, then Wickrest (the bench room).
    _set_block(tiles, 4, 0, 4, 8, T_EMPTY)
    _set_block(tiles, 2, 8, 24, 8, T_EMPTY)
    _set_block(tiles, 12, 13, 4, 1, T_ROCK)
    _set_block(tiles, 18, 11, 4, 1, T_ROCK)
    # East tunnel.
    _set_block(tiles, 26, 12, 10, 4, T_EMPTY)
    # Drip Gallery: a tall room with staggered ledges.
    _set_block(tiles, 36, 4, 16, 24, T_EMPTY)
    _set_block(tiles, 36, 16, 5, 1, T_ROCK)
    _set_block(tiles, 44, 19, 4, 1, T_ROCK)
    _set_block(tiles, 38, 22, 4, 1, T_ROCK)
    _set_block(tiles, 46, 25, 4, 1, T_ROCK)
    _set_block(tiles, 44, 13, 4, 1, T_ROCK)
    _set_block(tiles, 38, 10, 4, 1, T_ROCK)
    _set_block(tiles, 44, 7, 8, 1, T_ROCK)
    _set_block(tiles, 40, 27, 5, 1, T_SPIKE)
    # Upper tunnel to the shard cache.
    _set_block(tiles, 52, 4, 8, 3, T_EMPTY)
    _set_block(tiles, 60, 2, 9, 5, T_EMPTY)
    # Lower corridor with a spike pit.
    _set_block(tiles, 52, 24, 14, 4, T_EMPTY)
    _set_block(tiles, 57, 28, 3, 1, T_SPIKE)
    # The Warden's hall and the Emberwell shrine.
    _set_block(tiles, 66, 18, 27, 10, T_EMPTY)
    _set_block(tiles, 71, 24, 4, 1, T_ROCK)
    _set_block(tiles, 81, 24, 4, 1, T_ROCK)
    return tiles^


def _foe(kind: Int, tx: Int, ty: Int) -> Foe:
    """A foe standing on (or hovering in) tile `tx, ty`."""
    var w = Float32(36.0)
    var h = Float32(26.0)
    var hp = 2
    if kind == FOE_FLYER:
        w = 30.0
        h = 24.0
    elif kind == FOE_WARDEN:
        w = 64.0
        h = 72.0
        hp = 9
    var x = Float32(tx * TILE) + (Float32(TILE) - w) * 0.5
    var y = Float32((ty + 1) * TILE) - h - 0.01
    if kind == FOE_FLYER:
        y -= 8.0
    return Foe(kind, x, y, w, h, 0.0, 0.0, -1.0, hp, 0, 0.0, 0.0, -1, x, y, True)


def _spawn_foes(mut foes: List[Foe]):
    foes.clear()
    foes.append(_foe(FOE_CRAWLER, 20, 15))
    foes.append(_foe(FOE_CRAWLER, 31, 15))
    foes.append(_foe(FOE_FLYER, 45, 15))
    foes.append(_foe(FOE_FLYER, 42, 22))
    foes.append(_foe(FOE_CRAWLER, 47, 27))
    foes.append(_foe(FOE_FLYER, 64, 4))
    foes.append(_foe(FOE_CRAWLER, 54, 27))
    foes.append(_foe(FOE_CRAWLER, 63, 27))
    foes.append(_foe(FOE_FLYER, 76, 21))
    foes.append(_foe(FOE_WARDEN, 84, 27))


def _spawn_shards(mut shards: List[Shard]):
    shards.clear()
    for i in range(6):
        shards.append(Shard(Float32((61 + i) * TILE + 14), Float32(6 * TILE + 18), 0.0, False))
    shards.append(Shard(Float32(19 * TILE + 34), Float32(10 * TILE + 18), 0.0, False))
    shards.append(Shard(Float32(39 * TILE + 34), Float32(9 * TILE + 18), 0.0, False))


def _tile_at(tiles: List[Int], tx: Int, ty: Int) -> Int:
    if tx < 0 or ty < 0 or tx >= MAP_W or ty >= MAP_H:
        return T_ROCK
    return tiles[ty * MAP_W + tx]


def _rock_at(tiles: List[Int], wx: Float32, wy: Float32) -> Bool:
    if wx < 0 or wy < 0:
        return True
    return _tile_at(tiles, Int(wx) // TILE, Int(wy) // TILE) == T_ROCK


def _box_touches(tiles: List[Int], x: Float32, y: Float32, w: Float32, h: Float32, kind: Int) -> Bool:
    if x < 0 or y < 0:
        return kind == T_ROCK
    var tx0 = Int(x) // TILE
    var tx1 = Int(x + w) // TILE
    var ty0 = Int(y) // TILE
    var ty1 = Int(y + h) // TILE
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            if _tile_at(tiles, tx, ty) == kind:
                return True
    return False


def _move_x(tiles: List[Int], x: Float32, y: Float32, w: Float32, h: Float32, dx: Float32) -> Tuple[Float32, Bool]:
    var nx = x + dx
    if not _box_touches(tiles, nx, y, w, h, T_ROCK):
        return (nx, False)
    if dx > 0:
        var right = Int(nx + w) // TILE
        return (Float32(right * TILE) - w - 0.01, True)
    var left = Int(max(Float32(0.0), nx)) // TILE
    return (Float32((left + 1) * TILE) + 0.01, True)


def _move_y(tiles: List[Int], x: Float32, y: Float32, w: Float32, h: Float32, dy: Float32) -> Tuple[Float32, Bool]:
    var ny = y + dy
    if not _box_touches(tiles, x, ny, w, h, T_ROCK):
        return (ny, False)
    if dy > 0:
        var below = Int(ny + h) // TILE
        return (Float32(below * TILE) - h - 0.01, True)
    var above = Int(max(Float32(0.0), ny)) // TILE
    return (Float32((above + 1) * TILE) + 0.01, True)


def _overlap(ax: Float32, ay: Float32, aw: Float32, ah: Float32, bx: Float32, by: Float32, bw: Float32, bh: Float32) -> Bool:
    return ax < bx + bw and ax + aw > bx and ay < by + bh and ay + ah > by


def _toward(v: Float32, target: Float32, step: Float32) -> Float32:
    if v < target:
        return min(target, v + step)
    return max(target, v - step)


def _rand(mut seed: UInt32) -> Float32:
    seed ^= seed << 13
    seed ^= seed >> 17
    seed ^= seed << 5
    return Float32(Int(seed & 0xFFFF)) / 65535.0


def _hash(i: Int) -> Int:
    var v = UInt32(i) * UInt32(2654435761)
    v ^= v >> 15
    v *= UInt32(2246822519)
    v ^= v >> 13
    return Int(v & 0x7FFFFFFF)


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

struct GameState(Resource, Movable):
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.examples.emberwell.GameState")
    var headless: Bool
    var shot_out_path: String
    var shot_written: Bool
    var frame: Int
    var tweaks: TweakPanel
    var tiles: List[Int]
    var foes: List[Foe]
    var motes: List[Mote]
    var shards: List[Shard]
    var rng: UInt32
    var time: Float32
    # Player
    var px: Float32
    var py: Float32
    var pvx: Float32
    var pvy: Float32
    var facing: Float32
    var grounded: Bool
    var wall_dir: Float32
    var coyote: Float32
    var jump_buf: Float32
    var jump_was_down: Bool
    var lock_t: Float32
    var dash_t: Float32
    var dash_cd: Float32
    var dash_ready: Bool
    var slash_t: Float32
    var slash_cd: Float32
    var slash_dir: Int
    var swing_id: Int
    var pogo_swing: Int
    var hp: Int
    var ember: Int
    var shard_count: Int
    var invuln: Float32
    var heal_t: Float32
    var dead_t: Float32
    var safe_x: Float32
    var safe_y: Float32
    var bench_x: Float32
    var bench_y: Float32
    var shrine_x: Float32
    var shrine_y: Float32
    var won: Bool
    var hitstop: Float32
    var shake: Float32
    var note: String
    var note_t: Float32
    var cam_x: Float32
    var cam_y: Float32

    def __init__(out self, headless: Bool, shot_out_path: String):
        self.headless = headless
        self.shot_out_path = shot_out_path
        self.shot_written = False
        self.frame = 0
        self.tiles = _build_level()
        self.foes = List[Foe]()
        self.motes = List[Mote]()
        self.shards = List[Shard]()
        self.rng = UInt32(0x9E3779B9)
        self.time = 0.0
        self.px = Float32(6 * TILE) - PW * 0.5
        self.py = Float32(2 * TILE)
        self.pvx = 0.0
        self.pvy = 0.0
        self.facing = 1.0
        self.grounded = False
        self.wall_dir = 0.0
        self.coyote = 0.0
        self.jump_buf = 0.0
        self.jump_was_down = False
        self.lock_t = 0.0
        self.dash_t = 0.0
        self.dash_cd = 0.0
        self.dash_ready = True
        self.slash_t = 0.0
        self.slash_cd = 0.0
        self.slash_dir = 0
        self.swing_id = 0
        self.pogo_swing = -1
        self.hp = MAX_HP
        self.ember = 0
        self.shard_count = 0
        self.invuln = 0.0
        self.heal_t = 0.0
        self.dead_t = 0.0
        self.bench_x = Float32(8 * TILE)
        self.bench_y = Float32(16 * TILE)
        self.safe_x = self.bench_x
        self.safe_y = self.bench_y - PH - 0.01
        self.shrine_x = Float32(89 * TILE)
        self.shrine_y = Float32(28 * TILE)
        self.won = False
        self.hitstop = 0.0
        self.shake = 0.0
        self.note = String("THE MEADOW ENDS. THE WELL WAITS BELOW.")
        self.note_t = 5.0
        self.cam_x = 0.0
        self.cam_y = 0.0
        _spawn_foes(self.foes)
        _spawn_shards(self.shards)
        # F6: every value worth tuning by feel. Headless shots never load a saved file.
        self.tweaks = TweakPanel(path="build/emberwell_tweaks.cfg")
        _ = self.tweaks.number("move.run_speed", 300.0, 120.0, 600.0, 5.0)
        _ = self.tweaks.number("move.jump_speed", 820.0, 400.0, 1400.0, 10.0)
        _ = self.tweaks.number("move.gravity", 2200.0, 800.0, 4000.0, 50.0)
        _ = self.tweaks.number("move.fall_cap", 980.0, 400.0, 2000.0, 20.0)
        _ = self.tweaks.number("move.wall_slide", 130.0, 20.0, 600.0, 10.0)
        _ = self.tweaks.number("move.coyote_time", 0.10, 0.0, 0.3, 0.01)
        _ = self.tweaks.number("dash.speed", 780.0, 300.0, 1600.0, 10.0)
        _ = self.tweaks.number("dash.time", 0.16, 0.05, 0.5, 0.01)
        _ = self.tweaks.number("dash.cooldown", 0.45, 0.0, 2.0, 0.05)
        _ = self.tweaks.number("slash.range", 74.0, 30.0, 160.0, 2.0)
        _ = self.tweaks.number("slash.cooldown", 0.32, 0.05, 1.0, 0.01)
        _ = self.tweaks.number("slash.pogo", 640.0, 200.0, 1200.0, 10.0)
        _ = self.tweaks.number("slash.hitstop", 0.05, 0.0, 0.2, 0.01)
        _ = self.tweaks.number("camera.lookahead", 90.0, 0.0, 300.0, 5.0)
        _ = self.tweaks.number("camera.smooth", 6.0, 1.0, 20.0, 0.5)
        _ = self.tweaks.number("camera.shake", 7.0, 0.0, 30.0, 1.0)
        _ = self.tweaks.number("foes.speed", 1.0, 0.0, 3.0, 0.05)
        _ = self.tweaks.number("lantern.glow", 1.0, 0.0, 2.5, 0.05)
        var moods = List[String]()
        moods.append("Deepwater")
        moods.append("Fungal")
        moods.append("Ember")
        _ = self.tweaks.choice("mood.palette", moods^, 0)
        _ = self.tweaks.toggle("cheat.unbreakable", False)
        _ = self.tweaks.action("cheat.respawn")
        if not headless:
            _ = self.tweaks.load()


def _say(mut st: GameState, text: String, seconds: Float32):
    st.note = text
    st.note_t = seconds


def _burst(mut st: GameState, x: Float32, y: Float32, count: Int, color: UInt32, speed: Float32):
    for _ in range(count):
        var vx = (_rand(st.rng) - 0.5) * 2.0 * speed
        var vy = (_rand(st.rng) - 0.7) * 2.0 * speed
        var life = Float32(0.25) + _rand(st.rng) * 0.45
        st.motes.append(Mote(x, y, vx, vy, life, color, Float32(2.0) + _rand(st.rng) * 3.0))


def _respawn(mut st: GameState):
    st.px = st.bench_x + 8.0
    st.py = st.bench_y - PH - 0.01
    st.pvx = 0.0
    st.pvy = 0.0
    st.hp = MAX_HP
    st.invuln = 1.0
    st.dead_t = 0.0
    st.dash_t = 0.0
    st.slash_t = 0.0
    st.heal_t = 0.0
    st.won = False
    _spawn_foes(st.foes)
    _say(st, "THE LANTERN RELIGHTS AT WICKREST.", 3.0)


def _hurt(mut st: GameState, from_x: Float32):
    if st.invuln > 0 or st.dead_t > 0 or st.won:
        return
    if st.tweaks.on("cheat.unbreakable"):
        return
    st.hp -= 1
    st.invuln = 1.2
    st.lock_t = 0.22
    st.dash_t = 0.0
    st.heal_t = 0.0
    st.hitstop = 0.09
    st.shake = 0.3
    var away = Float32(1.0)
    if from_x > st.px + PW * 0.5:
        away = -1.0
    st.pvx = away * 330.0
    st.pvy = -380.0
    _burst(st, st.px + PW * 0.5, st.py + PH * 0.4, 14, 0xFFC766, 260.0)
    if st.hp <= 0:
        st.dead_t = 1.4
        st.pvx = 0.0
        _burst(st, st.px + PW * 0.5, st.py + PH * 0.4, 40, 0xFF8A3C, 420.0)
        _say(st, "THE FLAME GUTTERS OUT...", 2.0)


def _read_pad(st: GameState, imap: InputMap) -> Pad:
    var ax = Float32(0.0)
    if imap.is_down("left"):
        ax -= 1.0
    if imap.is_down("right"):
        ax += 1.0
    _ = st.frame
    return Pad(
        ax,
        imap.is_down("up"),
        imap.is_down("down"),
        imap.is_down("jump"),
        imap.just_pressed("jump"),
        imap.just_pressed("slash"),
        imap.just_pressed("dash"),
        imap.is_down("heal"),
        imap.just_pressed("up"),
    )


def _script_pad(frame: Int) -> Pad:
    """The scripted run used by `--shots`: drop in, run right, hop and slash."""
    var ax = Float32(1.0) if frame > 50 else Float32(0.0)
    var jump = frame > 118 and frame < 134
    return Pad(ax, False, False, jump, frame == 119, frame % 24 == 12 and frame > 100, False, False, False)


def _step_player(mut st: GameState, pad: Pad, h: Float32):
    var run = st.tweaks.get("move.run_speed")
    var gravity = st.tweaks.get("move.gravity")
    var ax = pad.ax
    if st.lock_t > 0 or st.heal_t > 0:
        ax = 0.0
    if st.dash_t > 0:
        st.dash_t -= h
        st.pvx = st.facing * st.tweaks.get("dash.speed")
        st.pvy = 0.0
        if st.dash_t <= 0:
            st.pvx = st.facing * run
    else:
        if ax != 0 and st.slash_t <= 0:
            st.facing = ax
        if st.lock_t <= 0:
            var accel = Float32(3600.0) if st.grounded else Float32(2400.0)
            st.pvx = _toward(st.pvx, ax * run, accel * h)
        st.pvy += gravity * h
        var cap = st.tweaks.get("move.fall_cap")
        if st.wall_dir != 0 and not st.grounded and ax == st.wall_dir and st.pvy > 0:
            cap = st.tweaks.get("move.wall_slide")
        if st.pvy > cap:
            st.pvy = cap
        if st.jump_buf > 0:
            var jump_speed = st.tweaks.get("move.jump_speed")
            if st.coyote > 0:
                st.pvy = -jump_speed
                st.coyote = 0.0
                st.jump_buf = 0.0
                st.grounded = False
                _burst(st, st.px + PW * 0.5, st.py + PH, 5, 0x6F8E96, 90.0)
            elif st.wall_dir != 0:
                st.pvy = -jump_speed * 0.92
                st.pvx = -st.wall_dir * run * 1.15
                st.facing = -st.wall_dir
                st.lock_t = 0.15
                st.jump_buf = 0.0
                st.dash_ready = True
                _burst(st, st.px + PW * 0.5 + st.wall_dir * 10.0, st.py + PH * 0.6, 5, 0x6F8E96, 90.0)

    var mx = _move_x(st.tiles, st.px, st.py, PW, PH, st.pvx * h)
    st.px = mx[0]
    if mx[1]:
        st.pvx = 0.0
    var was_falling = st.pvy
    var my = _move_y(st.tiles, st.px, st.py, PW, PH, st.pvy * h)
    st.py = my[0]
    var landed = False
    if my[1]:
        landed = st.pvy > 0
        st.pvy = 0.0
    var on_ground = landed or (st.pvy >= 0 and _box_touches(st.tiles, st.px, st.py + 2.0, PW, PH, T_ROCK))
    if on_ground and not st.grounded and was_falling > 500:
        _burst(st, st.px + PW * 0.5, st.py + PH, 7, 0x6F8E96, 110.0)
    st.grounded = on_ground
    if on_ground:
        st.coyote = st.tweaks.get("move.coyote_time")
        st.dash_ready = True
    else:
        st.coyote -= h
    st.wall_dir = 0.0
    if not on_ground:
        if _rock_at(st.tiles, st.px - 2.0, st.py + PH * 0.5):
            st.wall_dir = -1.0
        elif _rock_at(st.tiles, st.px + PW + 2.0, st.py + PH * 0.5):
            st.wall_dir = 1.0


def _slash_box(st: GameState, reach: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
    if st.slash_dir == 1:
        return (st.px + PW * 0.5 - 32.0, st.py - reach, Float32(64.0), reach)
    if st.slash_dir == 2:
        return (st.px + PW * 0.5 - 32.0, st.py + PH, Float32(64.0), reach)
    if st.facing > 0:
        return (st.px + PW, st.py - 8.0, reach, PH + 16.0)
    return (st.px - reach, st.py - 8.0, reach, PH + 16.0)


def _strike(mut st: GameState):
    """Applies the live slash to foes and spikes."""
    var reach = st.tweaks.get("slash.range")
    var box = _slash_box(st, reach)
    var pogo = False
    for i in range(len(st.foes)):
        var f = st.foes[i]
        if not f.alive or f.hit_swing == st.swing_id:
            continue
        if not _overlap(box[0], box[1], box[2], box[3], f.x, f.y, f.w, f.h):
            continue
        f.hit_swing = st.swing_id
        f.hp -= 1
        f.flash = 0.14
        var push = Float32(1.0) if f.x + f.w * 0.5 > st.px + PW * 0.5 else Float32(-1.0)
        if f.kind != FOE_WARDEN:
            f.vx = push * 260.0
            if f.kind == FOE_FLYER:
                f.vy = -120.0
        _burst(st, f.x + f.w * 0.5, f.y + f.h * 0.5, 10, 0xFFE2A8, 300.0)
        if st.ember < MAX_EMBER:
            st.ember += 1
        st.hitstop = st.tweaks.get("slash.hitstop")
        st.shake = max(st.shake, Float32(0.12))
        if st.slash_dir == 2:
            pogo = True
        elif st.slash_dir == 0 and st.dash_t <= 0:
            st.pvx = -push * 150.0
        if f.hp <= 0:
            f.alive = False
            _burst(st, f.x + f.w * 0.5, f.y + f.h * 0.5, 26, 0xFF8A3C, 380.0)
            var drops = 6 if f.kind == FOE_WARDEN else 2
            for d in range(drops):
                st.shards.append(Shard(f.x + f.w * 0.5 + Float32(d * 14 - drops * 7), f.y, -260.0, False))
            if f.kind == FOE_WARDEN:
                st.shake = 0.6
                _say(st, "THE WARDEN FALLS. THE SHRINE IS OPEN.", 4.0)
        st.foes[i] = f
    if st.slash_dir == 2 and st.pogo_swing != st.swing_id:
        if _box_touches(st.tiles, box[0], box[1], box[2], box[3], T_SPIKE):
            pogo = True
            _burst(st, st.px + PW * 0.5, box[1] + box[3], 8, 0xD8E6EA, 220.0)
    if pogo and st.pogo_swing != st.swing_id:
        st.pogo_swing = st.swing_id
        st.pvy = -st.tweaks.get("slash.pogo")
        st.dash_ready = True


def _step_foes(mut st: GameState, dt: Float32):
    var gravity = st.tweaks.get("move.gravity")
    var pace = st.tweaks.get("foes.speed")
    var pcx = st.px + PW * 0.5
    var pcy = st.py + PH * 0.5
    for i in range(len(st.foes)):
        var f = st.foes[i]
        if not f.alive:
            continue
        if f.flash > 0:
            f.flash -= dt
        var fcx = f.x + f.w * 0.5
        var fcy = f.y + f.h * 0.5
        if f.kind == FOE_FLYER:
            var tx = f.home_x + f.w * 0.5
            var ty = f.home_y + f.h * 0.5 + sin(st.time * 2.0 + Float32(i)) * 14.0
            var dx = pcx - fcx
            var dy = pcy - fcy
            if abs(dx) < 380 and abs(dy) < 300 and st.dead_t <= 0:
                tx = pcx
                ty = pcy - 10.0
            var sx = Float32(1.0) if tx > fcx else Float32(-1.0)
            var sy = Float32(1.0) if ty > fcy else Float32(-1.0)
            f.vx += sx * 420.0 * pace * dt
            f.vy += sy * 420.0 * pace * dt
            var top = Float32(165.0) * max(Float32(0.2), pace)
            f.vx = max(-top - 140.0, min(top + 140.0, f.vx))
            f.vy = max(-top, min(top, f.vy))
            f.vx *= 0.985
            f.vy *= 0.985
            f.dir = sx
            var fx = _move_x(st.tiles, f.x, f.y, f.w, f.h, f.vx * dt)
            f.x = fx[0]
            if fx[1]:
                f.vx = -f.vx * 0.5
            var fy = _move_y(st.tiles, f.x, f.y, f.w, f.h, f.vy * dt)
            f.y = fy[0]
            if fy[1]:
                f.vy = -f.vy * 0.5
        else:
            # Walkers: knockback drift, gravity, then their own pacing.
            f.vx = _toward(f.vx, 0.0, 900.0 * dt)
            f.vy = min(Float32(900.0), f.vy + gravity * dt)
            var kx = _move_x(st.tiles, f.x, f.y, f.w, f.h, f.vx * dt)
            f.x = kx[0]
            var ky = _move_y(st.tiles, f.x, f.y, f.w, f.h, f.vy * dt)
            f.y = ky[0]
            var standing = ky[1] and f.vy > 0
            if ky[1]:
                f.vy = 0.0
            var speed = Float32(62.0)
            if f.kind == FOE_WARDEN:
                speed = 48.0
                f.timer -= dt
                var near = abs(pcx - fcx) < 440 and abs(pcy - fcy) < 110 and st.dead_t <= 0
                if f.mode == 0 and near and f.timer <= 0:
                    f.mode = 1
                    f.timer = 0.6
                    f.dir = Float32(1.0) if pcx > fcx else Float32(-1.0)
                elif f.mode == 1:
                    speed = 0.0
                    if f.timer <= 0:
                        f.mode = 2
                        f.timer = 1.5
                elif f.mode == 2:
                    speed = 520.0
                    if f.timer <= 0:
                        f.mode = 3
                        f.timer = 0.7
                elif f.mode == 3:
                    speed = 0.0
                    if f.timer <= 0:
                        f.mode = 0
                        f.timer = 0.5
            if standing and speed > 0:
                var step = f.dir * speed * pace * dt
                var ahead = f.x + f.w + 2.0 + step if f.dir > 0 else f.x - 2.0 + step
                var wall = _rock_at(st.tiles, ahead, f.y + f.h * 0.5) or _rock_at(st.tiles, ahead, f.y + 4.0)
                var floor = _rock_at(st.tiles, ahead, f.y + f.h + 6.0)
                var spikes = _tile_at(st.tiles, Int(ahead) // TILE, Int(f.y + f.h - 4.0) // TILE) == T_SPIKE
                if wall or not floor or spikes:
                    if f.kind == FOE_WARDEN and f.mode == 2:
                        f.mode = 3
                        f.timer = 0.9
                        if wall:
                            st.shake = max(st.shake, Float32(0.35))
                            _burst(st, ahead, f.y + f.h * 0.5, 16, 0x8FA6AE, 300.0)
                    else:
                        f.dir = -f.dir
                else:
                    f.x += step
        if st.dead_t <= 0 and _overlap(st.px, st.py, PW, PH, f.x + 3.0, f.y + 3.0, f.w - 6.0, f.h - 6.0):
            _hurt(st, f.x + f.w * 0.5)
        st.foes[i] = f


def _step_shards_and_motes(mut st: GameState, dt: Float32):
    for i in range(len(st.shards)):
        var s = st.shards[i]
        if s.taken:
            continue
        if not _rock_at(st.tiles, s.x, s.y + 9.0):
            s.vy = min(Float32(700.0), s.vy + 1600.0 * dt)
            s.y += s.vy * dt
            if s.vy < 0 and _rock_at(st.tiles, s.x, s.y - 6.0):
                s.vy = 0.0
        else:
            s.vy = 0.0
        if st.dead_t <= 0 and _overlap(st.px - 6.0, st.py - 6.0, PW + 12.0, PH + 12.0, s.x - 7.0, s.y - 7.0, 14.0, 14.0):
            s.taken = True
            st.shard_count += 1
            _burst(st, s.x, s.y, 6, 0x9FE8FF, 160.0)
        st.shards[i] = s
    var i = 0
    while i < len(st.motes):
        var m = st.motes[i]
        m.life -= dt
        if m.life <= 0:
            st.motes[i] = st.motes[len(st.motes) - 1]
            _ = st.motes.pop()
            continue
        m.vy += 700.0 * dt
        m.x += m.vx * dt
        m.y += m.vy * dt
        st.motes[i] = m
        i += 1


def _tick(mut st: GameState, pad: Pad, dt: Float32, view_w: Float32, view_h: Float32):
    st.time += dt
    st.frame += 1
    if st.note_t > 0:
        st.note_t -= dt
    if st.shake > 0:
        st.shake -= dt
    if st.tweaks.fired("cheat.respawn"):
        _respawn(st)

    if st.hitstop > 0:
        st.hitstop -= dt
    elif st.dead_t > 0:
        st.dead_t -= dt
        _step_shards_and_motes(st, dt)
        if st.dead_t <= 0:
            _respawn(st)
    else:
        if st.invuln > 0:
            st.invuln -= dt
        if st.lock_t > 0:
            st.lock_t -= dt
        if st.dash_cd > 0:
            st.dash_cd -= dt
        if st.slash_cd > 0:
            st.slash_cd -= dt
        if st.jump_buf > 0:
            st.jump_buf -= dt
        if pad.jump_pressed:
            st.jump_buf = 0.12
        if st.jump_was_down and not pad.jump_down and st.pvy < 0 and st.dash_t <= 0:
            st.pvy *= 0.45
        st.jump_was_down = pad.jump_down

        if pad.dash_pressed and st.dash_ready and st.dash_cd <= 0 and st.heal_t <= 0:
            if pad.ax != 0:
                st.facing = pad.ax
            elif st.wall_dir != 0:
                st.facing = -st.wall_dir
            st.dash_t = st.tweaks.get("dash.time")
            st.dash_cd = st.tweaks.get("dash.cooldown")
            st.dash_ready = False
            st.lock_t = 0.0
            _burst(st, st.px + PW * 0.5, st.py + PH * 0.5, 8, 0x7FD6E8, 140.0)

        if pad.slash_pressed and st.slash_cd <= 0 and st.heal_t <= 0:
            st.slash_t = 0.14
            st.slash_cd = st.tweaks.get("slash.cooldown")
            st.swing_id += 1
            st.slash_dir = 0
            if pad.up:
                st.slash_dir = 1
            elif pad.down and not st.grounded:
                st.slash_dir = 2

        # Focus: stand still and hold to turn ember into health.
        var can_heal = pad.heal_down and st.grounded and st.ember >= HEAL_COST and st.hp < MAX_HP and st.dash_t <= 0
        if can_heal:
            st.heal_t += dt
            st.pvx = 0.0
            if st.heal_t >= 0.9:
                st.heal_t = 0.0
                st.hp += 1
                st.ember -= HEAL_COST
                _burst(st, st.px + PW * 0.5, st.py + 6.0, 18, 0xFFE2A8, 240.0)
        else:
            st.heal_t = 0.0

        var steps = max(1, min(6, Int(dt * 120.0 + 0.99)))
        var h = dt / Float32(steps)
        for _ in range(steps):
            _step_player(st, pad, h)
        if st.slash_t > 0:
            st.slash_t -= dt
            _strike(st)
        _step_foes(st, dt)
        _step_shards_and_motes(st, dt)

        # Spikes hurt, then put the wanderer back on the last safe ledge.
        if _box_touches(st.tiles, st.px + 3.0, st.py + 6.0, PW - 6.0, PH - 8.0, T_SPIKE):
            _hurt(st, st.px + PW * 0.5 - st.facing)
            if st.hp > 0:
                st.px = st.safe_x
                st.py = st.safe_y
                st.pvx = 0.0
                st.pvy = 0.0
                st.dash_t = 0.0
        elif st.grounded and st.invuln <= 0:
            var feet = st.py + PH + 6.0
            var clear = not _box_touches(st.tiles, st.px - 50.0, st.py, PW + 100.0, PH + 44.0, T_SPIKE)
            if clear and _rock_at(st.tiles, st.px, feet) and _rock_at(st.tiles, st.px + PW, feet):
                st.safe_x = st.px
                st.safe_y = st.py

        if _overlap(st.px, st.py, PW, PH, st.bench_x - 10.0, st.bench_y - 50.0, 90.0, 50.0):
            if pad.rest_pressed and st.grounded:
                st.hp = MAX_HP
                _spawn_foes(st.foes)
                _say(st, "RESTED AT WICKREST. THE CAVES STIR AGAIN.", 3.0)
                _burst(st, st.bench_x + 35.0, st.bench_y - 30.0, 20, 0xFFE2A8, 200.0)
        if not st.won and _overlap(st.px, st.py, PW, PH, st.shrine_x - 20.0, st.shrine_y - 120.0, 80.0, 120.0):
            var warden_alive = False
            for i in range(len(st.foes)):
                if st.foes[i].kind == FOE_WARDEN and st.foes[i].alive:
                    warden_alive = True
            if warden_alive:
                if st.note_t <= 0:
                    _say(st, "THE WARDEN STILL GUARDS THE WELL.", 2.0)
            else:
                st.won = True
                _burst(st, st.shrine_x + 20.0, st.shrine_y - 90.0, 60, 0xFFC766, 460.0)
                _say(st, "THE EMBERWELL BURNS AGAIN.  PRESS R TO DESCEND ONCE MORE.", 600.0)

    # Camera: follow with look-ahead, clamped to the map.
    var look = st.tweaks.get("camera.lookahead")
    var want_x = st.px + PW * 0.5 + st.facing * look - view_w * 0.5
    var want_y = st.py + PH * 0.5 - view_h * 0.56
    want_x = max(Float32(0.0), min(Float32(MAP_W * TILE) - view_w, want_x))
    want_y = max(Float32(0.0), min(Float32(MAP_H * TILE) - view_h, want_y))
    var k = min(Float32(1.0), st.tweaks.get("camera.smooth") * dt)
    if st.frame <= 1:
        k = 1.0
    st.cam_x += (want_x - st.cam_x) * k
    st.cam_y += (want_y - st.cam_y) * k


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def _rect(mut canvas: SimdCanvas, v: View, x: Float32, y: Float32, w: Float32, h: Float32, color: UInt32):
    var x0 = Int((x - v.cam_x) * v.s)
    var y0 = Int((y - v.cam_y) * v.s)
    var x1 = Int((x + w - v.cam_x) * v.s)
    var y1 = Int((y + h - v.cam_y) * v.s)
    canvas.draw_rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0), color)


def _blob(mut canvas: SimdCanvas, v: View, x: Float32, y: Float32, w: Float32, h: Float32, radius: Float32, color: UInt32, alpha: Int = 255):
    var x0 = Int((x - v.cam_x) * v.s)
    var y0 = Int((y - v.cam_y) * v.s)
    var x1 = Int((x + w - v.cam_x) * v.s)
    var y1 = Int((y + h - v.cam_y) * v.s)
    if x1 <= 0 or y1 <= 0 or x0 >= canvas.width or y0 >= canvas.height:
        return
    fill_round_rect(canvas, x0, y0, max(1, x1 - x0), max(1, y1 - y0), Int(radius * v.s), color, alpha)


def _glow(mut canvas: SimdCanvas, v: View, cx: Float32, cy: Float32, radius: Float32, color: UInt32, strength: Float32):
    if strength <= 0.01:
        return
    for ring in range(9):
        var r = radius * (Float32(1.0) - Float32(ring) * 0.1)
        var alpha = Int((Float32(3.0) + Float32(ring) * 1.6) * strength)
        _blob(canvas, v, cx - r, cy - r, r * 2.0, r * 2.0, r, color, min(120, alpha))


def _draw_backdrop(mut canvas: SimdCanvas, v: View, time: Float32, far: UInt32, mid: UInt32, dust: UInt32):
    var ground = Float32(MAP_H * TILE)
    for layer in range(2):
        var par = Float32(0.3) + Float32(layer) * 0.3
        var col = far if layer == 0 else mid
        var lv = View(v.cam_x * par, v.cam_y * par, v.s)
        for i in range(34):
            var hv = _hash(i * 7 + layer * 131)
            var x = Float32(i * 190 + hv % 110) - 200.0
            var w = Float32(50 + (hv >> 8) % 90)
            var drop = Float32(120 + (hv >> 4) % 420)
            var rise = Float32(100 + (hv >> 12) % 380)
            _rect(canvas, lv, x, -40.0, w, drop, col)
            _rect(canvas, lv, x + w * 0.25, drop - 40.0, w * 0.5, 46.0, col)
            _rect(canvas, lv, x + 30.0, ground * par + 420.0 - rise, w * 0.8, rise + 400.0, col)
    for i in range(70):
        var hv = _hash(i + 900)
        var span_x = canvas.width + 40
        var span_y = canvas.height + 40
        var drift = Int(time * Float32(6 + hv % 14) + v.cam_x * 0.5 * v.s)
        var sx = (((hv >> 3) - drift) % span_x + span_x) % span_x - 20
        var bob = Int(sin(time * 0.7 + Float32(i)) * 9.0 + v.cam_y * 0.5 * v.s)
        var sy = (((hv >> 11) - bob) % span_y + span_y) % span_y - 20
        var size = 2 + (hv >> 20) % 2
        canvas.draw_rect(sx, sy, size, size, dust)


def _draw_tiles(mut canvas: SimdCanvas, v: View, tiles: List[Int], rock: UInt32, rim: UInt32, edge: UInt32):
    var view_w = Float32(canvas.width) / v.s
    var view_h = Float32(canvas.height) / v.s
    var tx0 = max(0, Int(v.cam_x) // TILE - 1)
    var ty0 = max(0, Int(v.cam_y) // TILE - 1)
    var tx1 = min(MAP_W - 1, Int(v.cam_x + view_w) // TILE + 1)
    var ty1 = min(MAP_H - 1, Int(v.cam_y + view_h) // TILE + 1)
    var t = Float32(TILE)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            var kind = tiles[ty * MAP_W + tx]
            var x = Float32(tx * TILE)
            var y = Float32(ty * TILE)
            if kind == T_ROCK:
                _rect(canvas, v, x, y, t, t, rock)
                if ty > 0 and tiles[(ty - 1) * MAP_W + tx] != T_ROCK:
                    _rect(canvas, v, x, y, t, 5.0, rim)
                    var hv = _hash(tx * 31 + ty * 17)
                    _rect(canvas, v, x + Float32(hv % 28), y - 5.0, 3.0, 5.0, rim)
                    _rect(canvas, v, x + Float32((hv >> 6) % 30), y - 3.0, 2.0, 3.0, rim)
                if ty < MAP_H - 1 and tiles[(ty + 1) * MAP_W + tx] != T_ROCK:
                    _rect(canvas, v, x, y + t - 3.0, t, 3.0, edge)
                    var hv2 = _hash(tx * 13 + ty * 57)
                    if hv2 % 3 == 0:
                        _rect(canvas, v, x + Float32(hv2 % 30), y + t, 4.0, Float32(6 + (hv2 >> 5) % 16), rock)
                if tx > 0 and tiles[ty * MAP_W + tx - 1] != T_ROCK:
                    _rect(canvas, v, x, y, 3.0, t, edge)
                if tx < MAP_W - 1 and tiles[ty * MAP_W + tx + 1] != T_ROCK:
                    _rect(canvas, v, x + t - 3.0, y, 3.0, t, edge)
            elif kind == T_SPIKE:
                for k in range(4):
                    var sx = x + Float32(k * 10)
                    _rect(canvas, v, sx + 1.0, y + 26.0, 8.0, 14.0, 0x6F7F8A)
                    _rect(canvas, v, sx + 2.5, y + 14.0, 5.0, 12.0, 0x9FB0BA)
                    _rect(canvas, v, sx + 4.0, y + 5.0, 2.0, 9.0, 0xDCE8EE)


def _draw_props(mut canvas: SimdCanvas, v: View, st: GameState, glow: Float32):
    # Wickrest bench.
    var bx = st.bench_x
    var by = st.bench_y
    _glow(canvas, v, bx + 35.0, by - 46.0, 120.0, 0xFFB45A, glow * 0.6)
    _rect(canvas, v, bx, by - 16.0, 70.0, 6.0, 0x3A4654)
    _rect(canvas, v, bx + 4.0, by - 10.0, 6.0, 10.0, 0x2A333F)
    _rect(canvas, v, bx + 60.0, by - 10.0, 6.0, 10.0, 0x2A333F)
    _rect(canvas, v, bx + 64.0, by - 62.0, 4.0, 46.0, 0x2A333F)
    _blob(canvas, v, bx + 58.0, by - 76.0, 16.0, 18.0, 6.0, 0xFFC766)
    # The Emberwell shrine.
    var sx = st.shrine_x
    var sy = st.shrine_y
    var lit = st.won
    _glow(canvas, v, sx + 20.0, sy - 86.0, Float32(170.0) if lit else Float32(90.0), UInt32(0xFFB45A) if lit else UInt32(0x4E8A9A), glow)
    _rect(canvas, v, sx - 14.0, sy - 12.0, 68.0, 12.0, 0x2C3642)
    _rect(canvas, v, sx - 4.0, sy - 64.0, 10.0, 52.0, 0x37424F)
    _rect(canvas, v, sx + 34.0, sy - 64.0, 10.0, 52.0, 0x37424F)
    _rect(canvas, v, sx - 12.0, sy - 74.0, 64.0, 10.0, 0x445262)
    _blob(canvas, v, sx + 8.0, sy - 108.0, 24.0, 30.0, 10.0, UInt32(0xFFC766) if lit else UInt32(0x58727E))
    if lit:
        var lick = sin(st.time * 9.0) * 4.0
        _blob(canvas, v, sx + 13.0, sy - 122.0 + lick, 14.0, 22.0, 7.0, 0xFFF0C2)
    # Shards.
    for i in range(len(st.shards)):
        var s = st.shards[i]
        if s.taken:
            continue
        var bob = sin(st.time * 3.0 + Float32(i)) * 2.0
        _rect(canvas, v, s.x - 3.0, s.y - 7.0 + bob, 6.0, 14.0, 0x9FE8FF)
        _rect(canvas, v, s.x - 6.0, s.y - 3.0 + bob, 12.0, 6.0, 0x6FC4E6)
        _rect(canvas, v, s.x - 1.0, s.y - 4.0 + bob, 2.0, 5.0, 0xF2FDFF)


def _draw_foes(mut canvas: SimdCanvas, v: View, st: GameState):
    for i in range(len(st.foes)):
        var f = st.foes[i]
        if not f.alive:
            continue
        var hit = f.flash > 0
        if f.kind == FOE_CRAWLER:
            var shell = UInt32(0xF4E9DA) if hit else UInt32(0x3B3350)
            _blob(canvas, v, f.x, f.y, f.w, f.h, 12.0, shell)
            _rect(canvas, v, f.x + 4.0, f.y + f.h - 6.0, f.w - 8.0, 6.0, 0x1B1826)
            var step = sin(st.time * 14.0 + Float32(i)) * 2.0
            _rect(canvas, v, f.x + 6.0 + step, f.y + f.h - 2.0, 5.0, 3.0, 0x1B1826)
            _rect(canvas, v, f.x + f.w - 11.0 - step, f.y + f.h - 2.0, 5.0, 3.0, 0x1B1826)
            var ex = f.x + f.w - 10.0 if f.dir > 0 else f.x + 5.0
            _rect(canvas, v, ex, f.y + 9.0, 5.0, 5.0, 0xFF9A4A)
            _rect(canvas, v, f.x + f.w * 0.5 - 2.0, f.y - 5.0, 4.0, 6.0, shell)
        elif f.kind == FOE_FLYER:
            var body = UInt32(0xF4E9DA) if hit else UInt32(0x2F4A52)
            var flap = sin(st.time * 26.0 + Float32(i)) * 7.0
            _rect(canvas, v, f.x - 12.0, f.y + 4.0 + flap, 14.0, 5.0, 0x86B8C4)
            _rect(canvas, v, f.x + f.w - 2.0, f.y + 4.0 - flap, 14.0, 5.0, 0x86B8C4)
            _blob(canvas, v, f.x, f.y, f.w, f.h, 11.0, body)
            var fx = f.x + f.w - 11.0 if f.dir > 0 else f.x + 5.0
            _rect(canvas, v, fx, f.y + 8.0, 6.0, 6.0, 0xC8F4FF)
            _rect(canvas, v, f.x + f.w * 0.5 - 2.0, f.y + f.h - 1.0, 4.0, 7.0, body)
        else:
            var plate = UInt32(0xF4E9DA) if hit else UInt32(0x39404E)
            var lurch = Float32(0.0)
            if f.mode == 1:
                lurch = sin(st.time * 50.0) * 2.0
            _blob(canvas, v, f.x + lurch, f.y + 14.0, f.w, f.h - 14.0, 10.0, plate)
            _blob(canvas, v, f.x + 6.0 + lurch, f.y, f.w - 12.0, 34.0, 12.0, plate)
            _rect(canvas, v, f.x + 2.0 + lurch, f.y + 40.0, f.w - 4.0, 5.0, 0x20242E)
            _rect(canvas, v, f.x + 2.0 + lurch, f.y + 54.0, f.w - 4.0, 5.0, 0x20242E)
            var horn = f.x + f.w - 4.0 if f.dir > 0 else f.x - 12.0
            _rect(canvas, v, horn + lurch, f.y + 18.0, 16.0, 8.0, 0x8C97A6)
            var eye = UInt32(0xFF4A3A) if f.mode == 1 or f.mode == 2 else UInt32(0xFFB45A)
            if f.mode == 3:
                eye = 0x56606E
            var wx = f.x + f.w - 22.0 if f.dir > 0 else f.x + 10.0
            _rect(canvas, v, wx + lurch, f.y + 12.0, 12.0, 6.0, eye)


def _draw_player(mut canvas: SimdCanvas, v: View, st: GameState, glow: Float32):
    if st.dead_t > 0:
        return
    var cx = st.px + PW * 0.5
    var blink = st.invuln > 0 and (Int(st.time * 20.0) & 1) == 0
    _glow(canvas, v, cx, st.py + 8.0, 190.0, 0xFFB45A, glow)
    if st.heal_t > 0:
        _glow(canvas, v, cx, st.py + 8.0, 60.0 + st.heal_t * 90.0, 0xFFE2A8, 2.0)
    if blink:
        return
    var f = st.facing
    # Scarf trails behind the motion.
    var trail = -f
    if abs(st.pvx) < 30:
        trail = -f * 0.4
    for seg in range(4):
        var sway = sin(st.time * 9.0 + Float32(seg) * 0.9) * (Float32(1.5) + Float32(seg))
        var lift = min(Float32(10.0), max(Float32(-10.0), -st.pvy * 0.012)) * Float32(seg) * 0.4
        var qx = cx + trail * Float32(6 + seg * 7) - 4.0
        _rect(canvas, v, qx, st.py + 15.0 + sway * 0.5 - lift, 8.0, 5.0, 0x3FB8A8)
    # Cloak and legs.
    _blob(canvas, v, st.px - 1.0, st.py + 13.0, PW + 2.0, PH - 15.0, 7.0, 0x1A1F2C)
    var stride = Float32(0.0)
    if st.grounded and abs(st.pvx) > 30:
        stride = sin(st.time * 22.0) * 4.0
    _rect(canvas, v, st.px + 3.0 + stride, st.py + PH - 6.0, 6.0, 6.0, 0x10131C)
    _rect(canvas, v, st.px + PW - 9.0 - stride, st.py + PH - 6.0, 6.0, 6.0, 0x10131C)
    # Lantern head: a caged amber flame.
    _blob(canvas, v, st.px - 2.0, st.py - 4.0, PW + 4.0, 22.0, 8.0, 0x2A2F3A)
    _blob(canvas, v, st.px + 1.0, st.py - 1.0, PW - 2.0, 16.0, 6.0, 0xFFC766)
    var flick = sin(st.time * 17.0) * 1.5
    _blob(canvas, v, cx - 4.0 + f * 2.0, st.py + 2.0 + flick, 8.0, 10.0, 4.0, 0xFFF3CC)
    _rect(canvas, v, cx - 1.0, st.py - 1.0, 2.0, 16.0, 0x2A2F3A)
    _rect(canvas, v, cx - 3.0, st.py - 9.0, 6.0, 6.0, 0x2A2F3A)
    if st.dash_t > 0:
        for g in range(3):
            _blob(canvas, v, st.px - f * Float32(18 + g * 20), st.py + 4.0, PW, PH - 8.0, 8.0, 0x7FD6E8, 70 - g * 20)
    # Slash: a pale crescent of three strokes.
    if st.slash_t > 0:
        var reach = st.tweaks.get("slash.range")
        var grow = (Float32(0.14) - st.slash_t) / 0.14
        if st.slash_dir == 0:
            var base = st.px + PW if f > 0 else st.px
            for k in range(3):
                var len_k = reach * (Float32(0.55) + grow * 0.45) - Float32(k) * 10.0
                var yy = st.py + 2.0 + Float32(k) * 13.0
                var xx = base if f > 0 else base - len_k
                _blob(canvas, v, xx, yy, len_k, 7.0 - Float32(k), 3.0, 0xF4FBFF, 230 - k * 45)
        else:
            var top = st.py - reach * (Float32(0.55) + grow * 0.45) if st.slash_dir == 1 else st.py + PH
            for k in range(3):
                var len_k = reach * (Float32(0.55) + grow * 0.45) - Float32(k) * 10.0
                var xx = cx - 18.0 + Float32(k) * 13.0
                var yy = top + (Float32(k) * 10.0 if st.slash_dir == 1 else Float32(0.0))
                _blob(canvas, v, xx, yy, 7.0 - Float32(k), len_k, 3.0, 0xF4FBFF, 230 - k * 45)


def _draw_hud(mut canvas: SimdCanvas, st: GameState):
    var u = max(1, canvas.height // 360)
    var x = 14 * u
    var y = 12 * u
    for i in range(MAX_HP):
        var px = x + i * 17 * u
        fill_round_rect(canvas, px, y, 13 * u, 16 * u, 4 * u, 0x232936)
        if i < st.hp:
            fill_round_rect(canvas, px + 2 * u, y + 2 * u, 9 * u, 12 * u, 3 * u, 0xFFC766)
            fill_round_rect(canvas, px + 4 * u, y + 5 * u, 5 * u, 6 * u, 2 * u, 0xFFF3CC)
    var ey = y + 21 * u
    for i in range(MAX_EMBER):
        var col = UInt32(0xFF8A3C) if i < st.ember else UInt32(0x2A303C)
        canvas.draw_rect(x + i * 9 * u, ey, 7 * u, 4 * u, col)
        if i % HEAL_COST == HEAL_COST - 1:
            canvas.draw_rect(x + i * 9 * u + 7 * u, ey - u, u, 6 * u, 0x56606E)
    canvas.draw_rect(x, ey + 10 * u, 3 * u, 7 * u, 0x9FE8FF)
    canvas.draw_text(x + 7 * u, ey + 9 * u, String(st.shard_count), 0xCFF3FF, u)
    if st.note_t > 0 and st.note.byte_length() > 0:
        var tw = st.note.byte_length() * 6 * u
        var tx = (canvas.width - tw) // 2
        var ty = canvas.height - 44 * u
        canvas.draw_rect_dim(tx - 10 * u, ty - 5 * u, tw + 20 * u, 18 * u, 0x05070B)
        canvas.draw_text(tx, ty, st.note, 0xFFE2A8, u)
    if st.frame < 900 and not st.headless:
        canvas.draw_text(
            x,
            canvas.height - 14 * u,
            "A/D MOVE  SPACE JUMP  X SLASH  C DASH  V MEND  W REST  [F6] TWEAKS",
            0x6F8E96,
            u,
        )


def _render(mut canvas: SimdCanvas, st: GameState):
    var s = Float32(canvas.height) / 720.0
    var palette = st.tweaks.get_int("mood.palette")
    var top = UInt32(0x05090F)
    var bottom = UInt32(0x0E2230)
    var far = UInt32(0x0C1C28)
    var mid = UInt32(0x08141D)
    var rock = UInt32(0x04070B)
    var rim = UInt32(0x2F6F74)
    var edge = UInt32(0x12303A)
    var dust = UInt32(0x4E8A9A)
    if palette == 1:
        top = 0x070B08
        bottom = 0x14261A
        far = 0x10231A
        mid = 0x0A1810
        rim = 0x6FA044
        edge = 0x1E3A22
        dust = 0x9AC46A
    elif palette == 2:
        top = 0x0C0706
        bottom = 0x2A130E
        far = 0x221110
        mid = 0x160B0A
        rim = 0xB5562E
        edge = 0x43201A
        dust = 0xE08A4A
    var shake_px = Float32(0.0)
    var shake_py = Float32(0.0)
    if st.shake > 0:
        var amp = st.tweaks.get("camera.shake") * min(Float32(1.0), st.shake * 4.0)
        shake_px = sin(st.time * 91.0) * amp
        shake_py = sin(st.time * 77.0 + 1.3) * amp
    var v = View(st.cam_x + shake_px, st.cam_y + shake_py, s)
    var glow = st.tweaks.get("lantern.glow")
    canvas.clear(top, bottom)
    _draw_backdrop(canvas, v, st.time, far, mid, dust)
    _draw_props(canvas, v, st, glow)
    _draw_tiles(canvas, v, st.tiles, rock, rim, edge)
    _draw_foes(canvas, v, st)
    _draw_player(canvas, v, st, glow)
    for i in range(len(st.motes)):
        var m = st.motes[i]
        _rect(canvas, v, m.x, m.y, m.size, m.size, m.color)
    var band = canvas.height // 14
    canvas.draw_rect_dim(0, 0, canvas.width, band, 0x000000)
    canvas.draw_rect_dim(0, canvas.height - band, canvas.width, band, 0x000000)
    if st.dead_t > 0:
        canvas.draw_rect_dim(0, 0, canvas.width, canvas.height, 0x000000)
    _draw_hud(canvas, st)


# ---------------------------------------------------------------------------
# Systems
# ---------------------------------------------------------------------------

def _sys_pre_resize(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var win_opt = resources.get_ptr[WindowStateResource]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not win_opt or not rend_opt:
        return
    ref win_res = win_opt.value()[unsafe_offset=0]
    if win_res.resized and win_res.width > 0 and win_res.height > 0:
        _ = rend_opt.value()[unsafe_offset=0].resize(win_res.width, win_res.height)


def _sys_update(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[GameState]()
    if not st_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]

    var dt = Float32(1.0 / 60.0)
    var ft_opt = resources.get_ptr[FrameTime]()
    if ft_opt and not st.headless:
        dt = max(Float32(0.001), min(Float32(0.05), ft_opt.value()[unsafe_offset=0].delta_seconds))

    var view_w = Float32(1280.0)
    var view_h = Float32(720.0)
    var rend_opt = resources.get_ptr[ScalableRenderer]()
    if rend_opt and rend_opt.value()[unsafe_offset=0].height > 0:
        ref rend = rend_opt.value()[unsafe_offset=0]
        view_w = Float32(rend.width) * 720.0 / Float32(rend.height)

    var pad = Pad(0.0, False, False, False, False, False, False, False, False)
    if st.headless:
        pad = _script_pad(st.frame)
    else:
        var win_opt = resources.get_ptr_mut[WindowStateResource]()
        var in_opt = resources.get_ptr_mut[InputStateResource]()
        var imap_opt = resources.get_ptr[InputMap]()
        if in_opt and imap_opt:
            ref input_state = in_opt.value()[unsafe_offset=0].input
            ref imap = imap_opt.value()[unsafe_offset=0]
            if imap.just_pressed("quit"):
                if win_opt:
                    win_opt.value()[unsafe_offset=0].request_close()
                return
            var pointer_scale = Float32(1.0)
            if win_opt and win_opt.value()[unsafe_offset=0].width > 0:
                pointer_scale = Float32(st.tweaks.canvas_w) / Float32(win_opt.value()[unsafe_offset=0].width)
            if not st.tweaks.handle_input(input_state, pointer_scale):
                pad = _read_pad(st, imap)
                if imap.just_pressed("respawn"):
                    _respawn(st)
    _tick(st, pad, dt, view_w, view_h)


def _sys_present_or_shot(
    _world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    ref resources = res_ptr[unsafe_offset=0]
    var st_opt = resources.get_ptr_mut[GameState]()
    var rend_opt = resources.get_ptr_mut[ScalableRenderer]()
    if not st_opt or not rend_opt:
        return
    ref st = st_opt.value()[unsafe_offset=0]
    ref renderer = rend_opt.value()[unsafe_offset=0]

    if st.headless and st.frame < SHOT_FRAMES:
        return
    _render(renderer.cpu_canvas, st)
    if st.headless:
        if not st.shot_written:
            var pdir = parent_directory(st.shot_out_path)
            if pdir.byte_length() > 0 and pdir != ".":
                _ = make_dirs(pdir)
            _ = write_png(st.shot_out_path, renderer.cpu_canvas.pixels, renderer.width, renderer.height)
            st.shot_written = True
            print("[Emberwell] Wrote headless frame -> " + st.shot_out_path)
        return
    st.tweaks.render(renderer.cpu_canvas)
    var win_opt = resources.get_ptr_mut[WindowStateResource]()
    if win_opt:
        ref win_res = win_opt.value()[unsafe_offset=0]
        if len(win_res.windows) > 0:
            win_res.windows[0].present(renderer.cpu_canvas.pixels, renderer.width, renderer.height)


def _setup_input(mut app: EngineApp):
    var imap_opt = app.resources.get_ptr_mut[InputMap]()
    if not imap_opt:
        return
    ref imap = imap_opt.value()[unsafe_offset=0]
    var names = ["left", "right", "up", "down", "jump", "slash", "dash", "heal", "respawn", "quit"]
    for i in range(len(names)):
        _ = imap.register_action(names[i], ACTION_BOOL)
    var ctx = InputContext("emberwell", priority=10)
    ctx.bind_key("left", 65)
    ctx.bind_key("left", 263)
    ctx.bind_key("right", 68)
    ctx.bind_key("right", 262)
    ctx.bind_key("up", 87)
    ctx.bind_key("up", 265)
    ctx.bind_key("down", 83)
    ctx.bind_key("down", 264)
    ctx.bind_key("jump", 32)
    ctx.bind_key("jump", 90)
    ctx.bind_key("slash", 88)
    ctx.bind_key("slash", 74)
    ctx.bind_key("dash", 67)
    ctx.bind_key("dash", 75)
    ctx.bind_key("dash", 340)
    ctx.bind_key("heal", 86)
    ctx.bind_key("respawn", 82)
    ctx.bind_key("quit", 256)
    imap.add_context(ctx^)
    imap.push_context("emberwell")


def main():
    var shots = False
    var out_png = String("build/shots/emberwell.png")
    var args = argv()
    var ai = 1
    while ai < len(args):
        var a = String(args[ai])
        if a == "--shots" or a == "--headless-smoke":
            shots = True
        elif a == "--out" and ai + 1 < len(args):
            out_png = String(args[ai + 1])
            ai += 1
        ai += 1

    var no_display = (
        env_flag("FLINT_HEADLESS")
        or (
            env_value("FLINT_BACKEND").byte_length() == 0
            and env_value("WAYLAND_DISPLAY").byte_length() == 0
            and env_value("DISPLAY").byte_length() == 0
            and not on_virtual_console()
        )
    )
    var headless = shots or no_display

    var cfg = AppConfig(title="Emberwell", headless=headless, fixed_hz=Float32(60.0))
    var app = EngineApp(cfg^)
    app.add_plugin(TransformPlugin(snapshot_prev_in_fixed=False))
    app.add_plugin(WindowPlugin(headless=headless, width=1280, height=720, title="Emberwell"))
    app.add_plugin(InputPlugin(enable_evdev=not headless))
    app.add_plugin(RenderPlugin(tier=RENDER_TIER_0_HEADLESS_SIMD, width=1280, height=720))
    app.insert_resource[GameState](GameState(shots, out_png))

    _ = app.add_system(STAGE_PRE_UPDATE, "emberwell.pre_resize", _sys_pre_resize, exclusive=True)
    _ = app.add_system(STAGE_UPDATE, "emberwell.update", _sys_update, exclusive=True)
    _ = app.add_system(STAGE_LAST, "emberwell.present_or_shot", _sys_present_or_shot, exclusive=True)
    _setup_input(app)

    if shots:
        app.run(max_frames=SHOT_FRAMES + 1)
        return

    app.startup()
    var win_open = False
    var win_opt = app.resources.get_ptr[WindowStateResource]()
    if win_opt:
        win_open = win_opt.value()[unsafe_offset=0].is_open()
    if not win_open:
        print("[Emberwell] No display found. Run with '--shots' for a headless PNG.")
        app.shutdown()
        return

    var last_t = get_time()
    while True:
        var open_now = False
        var wo = app.resources.get_ptr[WindowStateResource]()
        if wo:
            open_now = wo.value()[unsafe_offset=0].is_open()
        if not open_now:
            break
        var now = get_time()
        var dt = Float32(min(0.05, max(0.001, now - last_t)))
        last_t = now
        app.step_one_frame(dt)

    app.shutdown()
