"""Flint Neon Wake — 100% Pure Mojo 1.2 Freestanding WASM32 Game Engine & 3D Geometry Core.

Compiles to freestanding `wasm32-unknown-unknown` (`neon_wake.wasm`) with zero heap
allocations and zero external dependencies at `-O3 --fp-mode contract=off --Werror`:
  - Procedural 3D TRON: Legacy megacity canyon (90+ stepped obsidian towers with vertical
    cyan pinstripes, curved elevated sky-viaducts, overhead orbital ring arch, sleek
    longitudinal highway speed-lanes)
  - Sculpted gull-wing needle-nose TRON interceptor (body, cyan wireframe edge trim,
    canopy, twin afterburner cones, 2-axis holographic Phase Shield rings, shockwave torus)
  - Deterministic 12-pilot 6-DoF arcade flight & dogfight simulation + dual-lookahead AI aces
  - Real-time 3D banked translucent energy-curtain ribbons (11 rivals) & twin blazing
    parallel white-cyan engine-wake ribbons (local player) written zero-copy into WASM memory
  - 4x4 column-major model/thruster/shockwave matrices, 20 dynamic clustered lights,
    spring-damped WebGPU chase camera matrix, and compact HUD/minimap telemetry tables.
"""

from std.math import abs, atan2, cos, exp, floor, max, min, pow, sin, sqrt, tan
from std.sys import size_of

comptime PI: Float32 = 3.14159265
comptime TWO_PI: Float32 = 6.28318531
comptime ARENA_HALF: Float32 = 740.0
comptime PILOT_COUNT: Int = 12
comptime MAX_BUILDINGS: Int = 160
comptime MAX_TRAIL_SAMPLES: Int = 96
comptime TWIN_MAX_SAMPLES: Int = 44
comptime MAX_LIGHTS: Int = 20
comptime MAX_EXPLOSIONS: Int = 8
comptime MAX_KILL_FEED: Int = 5

# Static procedural mesh staging capacities (reused sequentially for mesh_id = 0..11)
comptime STATIC_MAX_VERTS: Int = 49152
comptime STATIC_MAX_INDICES: Int = 73728

# Dynamic ribbon geometry capacities per pilot slot (slot 0 = twin wake, slots 1..11 = ribbons)
comptime RIBBON_VERTS_PER_SLOT: Int = MAX_TRAIL_SAMPLES * 4  # 384
comptime RIBBON_INDICES_PER_SLOT: Int = (MAX_TRAIL_SAMPLES - 1) * 3 * 6  # 1710

# Flight & combat tuning constants
comptime BASE_SPEED: Float32 = 78.0
comptime BOOST_SPEED: Float32 = 122.0
comptime MIN_SPEED: Float32 = 56.0
comptime SPEED_TO_KMH: Float32 = 10.0
comptime TRAIL_SAMPLE_DIST: Float32 = 4.2
comptime RIBBON_HIT_RADIUS: Float32 = 4.6
comptime RIBBON_HALF_H: Float32 = 5.4
comptime SHIELD_DURATION: Float32 = 1.35
comptime SHIELD_ENERGY_COST: Float32 = 36.0
comptime RESPAWN_TIME: Float32 = 2.4

# Static mesh IDs
comptime MESH_FLOOR: Int32 = 0
comptime MESH_GRID: Int32 = 1
comptime MESH_BUILDINGS: Int32 = 2
comptime MESH_CYAN_TRIM: Int32 = 3
comptime MESH_ICE_TRIM: Int32 = 4
comptime MESH_ORBITAL_ARCH: Int32 = 5
comptime MESH_JET_BODY: Int32 = 6
comptime MESH_JET_TRIM: Int32 = 7
comptime MESH_JET_CANOPY: Int32 = 8
comptime MESH_JET_THRUST: Int32 = 9
comptime MESH_SHIELD: Int32 = 10
comptime MESH_SHOCK: Int32 = 11

# Kill reason codes
comptime REASON_WAKE: Int32 = 0
comptime REASON_TOWER: Int32 = 1
comptime REASON_SELF: Int32 = 2


@always_inline
def _clamp(v: Float32, lo: Float32, hi: Float32) -> Float32:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _wrap_angle(a: Float32) -> Float32:
    var out = a
    while out > PI:
        out -= TWO_PI
    while out < -PI:
        out += TWO_PI
    return out


@always_inline
def _u8_clamp(v: Float32) -> UInt8:
    if v <= 0.0:
        return UInt8(0)
    if v >= 255.0:
        return UInt8(255)
    return UInt8(Int(v + 0.5))


@always_inline
def _rng_next(mut state: UInt32) -> Float32:
    # Deterministic mulberry32 PRNG
    state = state + UInt32(0x6D2B79F5)
    var t = (state ^ (state >> UInt32(15))) * (UInt32(1) | state)
    t = (t + ((t ^ (t >> UInt32(7))) * (UInt32(61) | t))) ^ t
    var u = t ^ (t >> UInt32(14))
    return Float32(u >> UInt32(8)) * Float32(1.0 / 16777216.0)


@fieldwise_init
struct V3(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32

    @always_inline
    def __add__(self, o: V3) -> V3:
        return V3(self.x + o.x, self.y + o.y, self.z + o.z)

    @always_inline
    def __sub__(self, o: V3) -> V3:
        return V3(self.x - o.x, self.y - o.y, self.z - o.z)

    @always_inline
    def __mul__(self, s: Float32) -> V3:
        return V3(self.x * s, self.y * s, self.z * s)

    @always_inline
    def length(self) -> Float32:
        return sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    @always_inline
    def normalized(self) -> V3:
        var l = self.length()
        if l < Float32(1e-6):
            return V3(0.0, 1.0, 0.0)
        var inv = Float32(1.0) / l
        return V3(self.x * inv, self.y * inv, self.z * inv)


@always_inline
def _cross(a: V3, b: V3) -> V3:
    return V3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    )


@fieldwise_init
struct JetBasis(Copyable, ImplicitlyCopyable, Movable):
    var right: V3
    var up: V3
    var forward: V3


@always_inline
def _jet_basis(yaw: Float32, pitch: Float32, roll: Float32) -> JetBasis:
    var cy = cos(yaw)
    var sy = sin(yaw)
    var cp = cos(pitch)
    var sp = sin(pitch)
    var cr = cos(roll)
    var sr = sin(roll)
    var fwd = V3(sy * cp, sp, cy * cp)
    var r0 = V3(cy, 0.0, -sy)
    var u0 = V3(-sy * sp, cp, -cy * sp)
    var right = V3(r0.x * cr + u0.x * sr, r0.y * cr + u0.y * sr, r0.z * cr + u0.z * sr)
    var up = V3(u0.x * cr - r0.x * sr, u0.y * cr - r0.y * sr, u0.z * cr - r0.z * sr)
    return JetBasis(right, up, fwd)


@always_inline
def _pilot_color(id: Int) -> V3:
    if id == 0:
        return V3(0.10, 0.92, 1.00)  # Electric Cyan (FLINT-1)
    if id == 1:
        return V3(1.00, 0.50, 0.08)  # Solar Orange (VECTOR)
    if id == 2:
        return V3(0.68, 0.26, 1.00)  # Neon Violet (ORBIT)
    if id == 3:
        return V3(0.16, 1.00, 0.48)  # Cyber Emerald (KITE)
    if id == 4:
        return V3(1.00, 0.16, 0.58)  # Hot Magenta (AXIOM)
    if id == 5:
        return V3(1.00, 0.86, 0.16)  # Orbital Gold (ECHO)
    if id == 6:
        return V3(0.18, 0.65, 1.00)  # Cobalt Pulse (VEGA)
    if id == 7:
        return V3(1.00, 0.24, 0.22)  # Crimson Flare (NOVA)
    if id == 8:
        return V3(0.42, 1.00, 0.92)  # Ice Mint (PULSE)
    if id == 9:
        return V3(0.94, 0.34, 1.00)  # Orchid Plasma (APEX)
    if id == 10:
        return V3(0.76, 1.00, 0.18)  # Acid Lime (LYRA)
    return V3(1.00, 0.68, 0.32)      # Amber Glow (ZERO)


@always_inline
def _dist_sq_point_seg(p: V3, a: V3, b: V3) -> Float32:
    var v = b - a
    var w = p - a
    var len_sq = v.x * v.x + v.y * v.y + v.z * v.z
    var t = Float32(0.0)
    if len_sq > Float32(1e-6):
        t = _clamp((w.x * v.x + w.y * v.y + w.z * v.z) / len_sq, 0.0, 1.0)
    var d = p - (a + v * t)
    return d.x * d.x + d.y * d.y + d.z * d.z


@fieldwise_init
struct BuildingRec(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var z: Float32
    var w: Float32
    var d: Float32
    var h: Float32
    var tier_h: Float32
    var mullions: Int32
    var flags: Int32  # bit 0: isCanyonWall, bit 1: hasSpire

    def __init__(out self):
        self.x = 0.0
        self.z = 0.0
        self.w = 0.0
        self.d = 0.0
        self.h = 0.0
        self.tier_h = 0.0
        self.mullions = 2
        self.flags = 0


@fieldwise_init
struct TrailPt(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var ux: Float32
    var uy: Float32
    var uz: Float32
    var rx: Float32
    var ry: Float32
    var rz: Float32
    var half_h: Float32

    def __init__(out self):
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.ux = 0.0
        self.uy = 1.0
        self.uz = 0.0
        self.rx = 1.0
        self.ry = 0.0
        self.rz = 0.0
        self.half_h = RIBBON_HALF_H


@fieldwise_init
struct PilotRec(Copyable, ImplicitlyCopyable, Movable):
    var alive: Int32
    var is_remote: Int32
    var boosting: Int32
    var kills: Int32
    var deaths: Int32
    var ai_target: Int32
    var trail_head: Int32
    var trail_count: Int32
    var x: Float32
    var y: Float32
    var z: Float32
    var yaw: Float32
    var pitch: Float32
    var roll: Float32
    var speed: Float32
    var hull: Float32
    var energy: Float32
    var shield_timer: Float32
    var invuln_timer: Float32
    var respawn_timer: Float32
    var near_hazard: Float32
    var last_tx: Float32
    var last_ty: Float32
    var last_tz: Float32
    var ai_bias: Float32
    var ai_alt: Float32
    var ai_timer: Float32
    # Remote multiplayer interpolation target
    var net_x: Float32
    var net_y: Float32
    var net_z: Float32
    var net_yaw: Float32
    var net_pitch: Float32
    var net_roll: Float32
    var net_speed: Float32
    var net_flags: Int32

    def __init__(out self):
        self.alive = 1
        self.is_remote = 0
        self.boosting = 0
        self.kills = 0
        self.deaths = 0
        self.ai_target = 1
        self.trail_head = 0
        self.trail_count = 0
        self.x = 0.0
        self.y = 12.0
        self.z = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.roll = 0.0
        self.speed = BASE_SPEED
        self.hull = 100.0
        self.energy = 85.0
        self.shield_timer = 0.0
        self.invuln_timer = 1.0
        self.respawn_timer = 0.0
        self.near_hazard = 999.0
        self.last_tx = 0.0
        self.last_ty = 12.0
        self.last_tz = 0.0
        self.ai_bias = 0.35
        self.ai_alt = 24.0
        self.ai_timer = 1.5
        self.net_x = 0.0
        self.net_y = 12.0
        self.net_z = 0.0
        self.net_yaw = 0.0
        self.net_pitch = 0.0
        self.net_roll = 0.0
        self.net_speed = BASE_SPEED
        self.net_flags = 0


@fieldwise_init
struct ExplosionRec(Copyable, ImplicitlyCopyable, Movable):
    var active: Int32
    var x: Float32
    var y: Float32
    var z: Float32
    var r: Float32
    var g: Float32
    var b: Float32
    var age: Float32
    var max_age: Float32

    def __init__(out self):
        self.active = 0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.r = 1.0
        self.g = 0.5
        self.b = 0.1
        self.age = 0.0
        self.max_age = 0.85


struct NeonWakeWasmState(Copyable, Movable):
    """Complete zero-allocation WASM linear-memory state for Flint Neon Wake."""

    # Simulation globals
    var rng_state: UInt32
    var time: Float32
    var demo_autopilot: Int32
    var camera_mode: Int32
    var building_count: Int32
    var kill_feed_count: Int32
    var event_seq: Int32
    var last_event_type: Int32   # 0=none, 1=shield, 2=local_kill, 3=local_death, 4=other_kill
    var last_event_victim: Int32
    var explosion_count: Int32

    # Spring-damped chase camera state
    var cam_eye_x: Float32
    var cam_eye_y: Float32
    var cam_eye_z: Float32
    var cam_tgt_x: Float32
    var cam_tgt_y: Float32
    var cam_tgt_z: Float32
    var cam_up_x: Float32
    var cam_up_y: Float32
    var cam_up_z: Float32

    # City & Pilot data
    var buildings: Array[BuildingRec, MAX_BUILDINGS]
    var pilots: Array[PilotRec, PILOT_COUNT]
    var trails: Array[TrailPt, PILOT_COUNT * MAX_TRAIL_SAMPLES]
    var explosions: Array[ExplosionRec, MAX_EXPLOSIONS]

    # Static mesh staging buffers (populated on demand by `flint_nw_build_mesh`)
    var static_vert_count: Int32
    var static_idx_count: Int32
    var static_pos: Array[Float32, STATIC_MAX_VERTS * 3]
    var static_norm: Array[Float32, STATIC_MAX_VERTS * 3]
    var static_uv: Array[Float32, STATIC_MAX_VERTS * 2]
    var static_idx: Array[UInt32, STATIC_MAX_INDICES]

    # Dynamic per-frame 3D ribbon & twin-wake buffers (12 slots zero-copy to WebGPU!)
    var ribbon_active: Array[Int32, PILOT_COUNT]
    var ribbon_pos: Array[Float32, PILOT_COUNT * RIBBON_VERTS_PER_SLOT * 3]
    var ribbon_norm: Array[Float32, PILOT_COUNT * RIBBON_VERTS_PER_SLOT * 3]
    var ribbon_uv: Array[Float32, PILOT_COUNT * RIBBON_VERTS_PER_SLOT * 2]
    var ribbon_col: Array[UInt8, PILOT_COUNT * RIBBON_VERTS_PER_SLOT * 4]
    var ribbon_idx: Array[UInt32, PILOT_COUNT * RIBBON_INDICES_PER_SLOT]

    # Per-frame WebGPU transforms, clustered lights, camera & HUD tables
    var jet_mats: Array[Float32, PILOT_COUNT * 16]
    var thrust_mats: Array[Float32, PILOT_COUNT * 16]
    var shock_mats: Array[Float32, MAX_EXPLOSIONS * 16]
    var shock_info: Array[Float32, MAX_EXPLOSIONS * 4]
    var lights: Array[Float32, MAX_LIGHTS * 16]
    var camera_buf: Array[Float32, 32]
    var pilot_hud: Array[Float32, PILOT_COUNT * 16]
    var radar_buildings: Array[Float32, MAX_BUILDINGS * 4]
    var radar_trails: Array[Float32, PILOT_COUNT * MAX_TRAIL_SAMPLES * 2]
    var radar_trail_counts: Array[Int32, PILOT_COUNT]
    var kill_feed: Array[Int32, MAX_KILL_FEED * 4]

    # ------------------------------------------------------------------
    # Static Mesh Staging Helpers (Pure Mojo Geometry Builder)
    # ------------------------------------------------------------------
    def _reset_static(mut self):
        self.static_vert_count = 0
        self.static_idx_count = 0

    def _add_tri(
        mut self,
        a: V3, b: V3, c: V3,
        nx: Float32, ny: Float32, nz: Float32,
        ua0: Float32 = 0.0, ua1: Float32 = 0.0,
        ub0: Float32 = 1.0, ub1: Float32 = 0.0,
        uc0: Float32 = 0.0, uc1: Float32 = 1.0,
    ):
        var base = Int(self.static_vert_count)
        var ic = Int(self.static_idx_count)
        if base + 3 > STATIC_MAX_VERTS or ic + 3 > STATIC_MAX_INDICES:
            return
        var n = V3(nx, ny, nz)
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            n = _cross(b - a, c - a).normalized()
        var p0 = base * 3
        self.static_pos[p0] = a.x; self.static_pos[p0 + 1] = a.y; self.static_pos[p0 + 2] = a.z
        self.static_pos[p0 + 3] = b.x; self.static_pos[p0 + 4] = b.y; self.static_pos[p0 + 5] = b.z
        self.static_pos[p0 + 6] = c.x; self.static_pos[p0 + 7] = c.y; self.static_pos[p0 + 8] = c.z
        for k in range(3):
            var nk = p0 + k * 3
            self.static_norm[nk] = n.x; self.static_norm[nk + 1] = n.y; self.static_norm[nk + 2] = n.z
        var u0 = base * 2
        self.static_uv[u0] = ua0; self.static_uv[u0 + 1] = ua1
        self.static_uv[u0 + 2] = ub0; self.static_uv[u0 + 3] = ub1
        self.static_uv[u0 + 4] = uc0; self.static_uv[u0 + 5] = uc1
        self.static_idx[ic] = UInt32(base)
        self.static_idx[ic + 1] = UInt32(base + 1)
        self.static_idx[ic + 2] = UInt32(base + 2)
        self.static_vert_count = Int32(base + 3)
        self.static_idx_count = Int32(ic + 3)

    def _add_quad(mut self, a: V3, b: V3, c: V3, d: V3, nx: Float32 = 0.0, ny: Float32 = 0.0, nz: Float32 = 0.0):
        var base = Int(self.static_vert_count)
        var ic = Int(self.static_idx_count)
        if base + 4 > STATIC_MAX_VERTS or ic + 6 > STATIC_MAX_INDICES:
            return
        var n = V3(nx, ny, nz)
        if nx == 0.0 and ny == 0.0 and nz == 0.0:
            n = _cross(b - a, c - a).normalized()
        var p0 = base * 3
        self.static_pos[p0] = a.x; self.static_pos[p0 + 1] = a.y; self.static_pos[p0 + 2] = a.z
        self.static_pos[p0 + 3] = b.x; self.static_pos[p0 + 4] = b.y; self.static_pos[p0 + 5] = b.z
        self.static_pos[p0 + 6] = c.x; self.static_pos[p0 + 7] = c.y; self.static_pos[p0 + 8] = c.z
        self.static_pos[p0 + 9] = d.x; self.static_pos[p0 + 10] = d.y; self.static_pos[p0 + 11] = d.z
        for k in range(4):
            var nk = p0 + k * 3
            self.static_norm[nk] = n.x; self.static_norm[nk + 1] = n.y; self.static_norm[nk + 2] = n.z
        var u0 = base * 2
        self.static_uv[u0] = 0.0; self.static_uv[u0 + 1] = 0.0
        self.static_uv[u0 + 2] = 1.0; self.static_uv[u0 + 3] = 0.0
        self.static_uv[u0 + 4] = 1.0; self.static_uv[u0 + 5] = 1.0
        self.static_uv[u0 + 6] = 0.0; self.static_uv[u0 + 7] = 1.0
        self.static_idx[ic] = UInt32(base)
        self.static_idx[ic + 1] = UInt32(base + 1)
        self.static_idx[ic + 2] = UInt32(base + 2)
        self.static_idx[ic + 3] = UInt32(base)
        self.static_idx[ic + 4] = UInt32(base + 2)
        self.static_idx[ic + 5] = UInt32(base + 3)
        self.static_vert_count = Int32(base + 4)
        self.static_idx_count = Int32(ic + 6)

    def _add_box(mut self, cx: Float32, cy: Float32, cz: Float32, sx: Float32, sy: Float32, sz: Float32):
        var hx = sx * 0.5
        var hy = sy * 0.5
        var hz = sz * 0.5
        var x0 = cx - hx; var x1 = cx + hx
        var y0 = cy - hy; var y1 = cy + hy
        var z0 = cz - hz; var z1 = cz + hz
        self._add_quad(V3(x0, y0, z1), V3(x1, y0, z1), V3(x1, y1, z1), V3(x0, y1, z1), 0.0, 0.0, 1.0)
        self._add_quad(V3(x1, y0, z0), V3(x0, y0, z0), V3(x0, y1, z0), V3(x1, y1, z0), 0.0, 0.0, -1.0)
        self._add_quad(V3(x1, y0, z1), V3(x1, y0, z0), V3(x1, y1, z0), V3(x1, y1, z1), 1.0, 0.0, 0.0)
        self._add_quad(V3(x0, y0, z0), V3(x0, y0, z1), V3(x0, y1, z1), V3(x0, y1, z0), -1.0, 0.0, 0.0)
        self._add_quad(V3(x0, y1, z1), V3(x1, y1, z1), V3(x1, y1, z0), V3(x0, y1, z0), 0.0, 1.0, 0.0)
        self._add_quad(V3(x0, y0, z0), V3(x1, y0, z0), V3(x1, y0, z1), V3(x0, y0, z1), 0.0, -1.0, 0.0)

    def _add_beam(mut self, p0: V3, p1: V3, radius: Float32):
        var d = p1 - p0
        var len = d.length()
        if len < Float32(1e-4):
            return
        var f = d * (Float32(1.0) / len)
        var ref_v = V3(0.0, 1.0, 0.0) if abs(f.y) < Float32(0.9) else V3(1.0, 0.0, 0.0)
        var r = _cross(f, ref_v).normalized()
        var u = _cross(r, f)
        var d0 = r * radius
        var d1 = u * radius
        var d2 = r * (-radius)
        var d3 = u * (-radius)
        var a0 = p0 + d0; var a1 = p0 + d1; var a2 = p0 + d2; var a3 = p0 + d3
        var b0 = p1 + d0; var b1 = p1 + d1; var b2 = p1 + d2; var b3 = p1 + d3
        self._add_quad(a0, a1, b1, b0)
        self._add_quad(a1, a2, b2, b1)
        self._add_quad(a2, a3, b3, b2)
        self._add_quad(a3, a0, b0, b3)

    def _add_torus(
        mut self, cx: Float32, cy: Float32, cz: Float32,
        major_r: Float32, minor_r: Float32, major_segs: Int, minor_segs: Int,
        tilt_x: Float32, tilt_z: Float32,
    ):
        var base = Int(self.static_vert_count)
        var need_v = (major_segs + 1) * (minor_segs + 1)
        var need_i = major_segs * minor_segs * 6
        if base + need_v > STATIC_MAX_VERTS or Int(self.static_idx_count) + need_i > STATIC_MAX_INDICES:
            return
        var ctx = cos(tilt_x); var stx = sin(tilt_x)
        var ctz = cos(tilt_z); var stz = sin(tilt_z)
        var vi = base
        for i in range(major_segs + 1):
            var u = Float32(i) / Float32(major_segs) * TWO_PI
            var cu = cos(u); var su = sin(u)
            for j in range(minor_segs + 1):
                var v = Float32(j) / Float32(minor_segs) * TWO_PI
                var cv = cos(v); var sv = sin(v)
                var r = major_r + minor_r * cv
                var lx = r * cu; var ly = minor_r * sv; var lz = r * su
                var y1 = ly * ctx - lz * stx; var z1 = ly * stx + lz * ctx
                var px = lx * ctz - y1 * stz; var py = lx * stz + y1 * ctz
                var nx0 = cv * cu; var ny0 = sv; var nz0 = cv * su
                var ny1 = ny0 * ctx - nz0 * stx; var nz1 = ny0 * stx + nz0 * ctx
                var nx = nx0 * ctz - ny1 * stz; var ny = nx0 * stz + ny1 * ctz
                var p3 = vi * 3
                self.static_pos[p3] = cx + px; self.static_pos[p3 + 1] = cy + py; self.static_pos[p3 + 2] = cz + z1
                self.static_norm[p3] = nx; self.static_norm[p3 + 1] = ny; self.static_norm[p3 + 2] = nz1
                var u2 = vi * 2
                self.static_uv[u2] = Float32(i) / Float32(major_segs)
                self.static_uv[u2 + 1] = Float32(j) / Float32(minor_segs)
                vi += 1
        var stride = minor_segs + 1
        var ic = Int(self.static_idx_count)
        for i in range(major_segs):
            for j in range(minor_segs):
                var a = base + i * stride + j
                var b = a + stride
                var c = b + 1
                var d = a + 1
                self.static_idx[ic] = UInt32(a); self.static_idx[ic + 1] = UInt32(b); self.static_idx[ic + 2] = UInt32(c)
                self.static_idx[ic + 3] = UInt32(a); self.static_idx[ic + 4] = UInt32(c); self.static_idx[ic + 5] = UInt32(d)
                ic += 6
        self.static_vert_count = Int32(vi)
        self.static_idx_count = Int32(ic)

    def _add_cone_z(mut self, cx: Float32, cy: Float32, z_tip: Float32, z_base: Float32, radius: Float32, segs: Int):
        var base = Int(self.static_vert_count)
        var need_v = (segs + 1) * 2
        var need_i = segs * 3
        if base + need_v > STATIC_MAX_VERTS or Int(self.static_idx_count) + need_i > STATIC_MAX_INDICES:
            return
        var dz = z_base - z_tip
        var slope = radius / max(Float32(1e-4), abs(dz))
        var vi = base
        for i in range(segs + 1):
            var a = Float32(i) / Float32(segs) * TWO_PI
            var ca = cos(a); var sa = sin(a)
            var nl = sqrt(ca * ca + sa * sa + slope * slope)
            var nx = ca / nl; var ny = sa / nl
            var nz = (-slope if dz >= 0.0 else slope) / nl
            var p3 = vi * 3
            self.static_pos[p3] = cx; self.static_pos[p3 + 1] = cy; self.static_pos[p3 + 2] = z_tip
            self.static_norm[p3] = nx; self.static_norm[p3 + 1] = ny; self.static_norm[p3 + 2] = nz
            self.static_uv[vi * 2] = Float32(i) / Float32(segs); self.static_uv[vi * 2 + 1] = 0.0
            vi += 1
            p3 = vi * 3
            self.static_pos[p3] = cx + ca * radius; self.static_pos[p3 + 1] = cy + sa * radius; self.static_pos[p3 + 2] = z_base
            self.static_norm[p3] = nx; self.static_norm[p3 + 1] = ny; self.static_norm[p3 + 2] = nz
            self.static_uv[vi * 2] = Float32(i) / Float32(segs); self.static_uv[vi * 2 + 1] = 1.0
            vi += 1
        var ic = Int(self.static_idx_count)
        for i in range(segs):
            var t0 = base + i * 2
            var b0 = t0 + 1
            var b1 = t0 + 3
            if dz >= 0.0:
                self.static_idx[ic] = UInt32(t0); self.static_idx[ic + 1] = UInt32(b1); self.static_idx[ic + 2] = UInt32(b0)
            else:
                self.static_idx[ic] = UInt32(t0); self.static_idx[ic + 1] = UInt32(b0); self.static_idx[ic + 2] = UInt32(b1)
            ic += 3
        self.static_vert_count = Int32(vi)
        self.static_idx_count = Int32(ic)

    # ------------------------------------------------------------------
    # City Layout & Procedural Mesh Generation (100% Pure Mojo!)
    # ------------------------------------------------------------------
    def _generate_city_layout(mut self, seed: UInt32):
        var rng = seed
        var count = 0
        var cell = Float32(104.0)
        for gx in range(-6, 7):
            for gz in range(-6, 7):
                if gx == 0 and abs(gz) <= 5:
                    continue
                if gz == 0 and abs(gx) <= 2:
                    continue
                var cx = Float32(gx) * cell + (_rng_next(rng) - 0.5) * 18.0
                var cz = Float32(gz) * cell + (_rng_next(rng) - 0.5) * 18.0
                var dist = sqrt(cx * cx + cz * cz)
                if dist > ARENA_HALF - 25.0:
                    continue
                if abs(cx) < 82.0 and abs(cz) < 420.0:
                    continue
                if _rng_next(rng) < Float32(0.16):
                    continue
                if count >= MAX_BUILDINGS - 1:
                    continue
                var is_canyon = abs(gx) == 1
                var w = (Float32(34.0) + _rng_next(rng) * 24.0) if is_canyon else (Float32(28.0) + _rng_next(rng) * 40.0)
                var d = (Float32(36.0) + _rng_next(rng) * 28.0) if is_canyon else (Float32(28.0) + _rng_next(rng) * 40.0)
                var ring_f = min(Float32(1.25), Float32(0.72) + dist / Float32(520.0))
                var h = (Float32(135.0) + _rng_next(rng) * 145.0) if is_canyon else ((Float32(68.0) + _rng_next(rng) * 175.0) * ring_f)
                var mul = Int32(4 + Int(_rng_next(rng) * 4.0)) if is_canyon else Int32(2 + Int(_rng_next(rng) * 3.0))
                var spire = _rng_next(rng) < Float32(0.35)
                var fl = Int32(1 if is_canyon else 0) | Int32(2 if spire else 0)
                var th = h * Float32(0.68) if h > Float32(155.0) else Float32(0.0)
                self.buildings[count] = BuildingRec(cx, cz, w, d, h, th, mul, fl)
                var rb = count * 4
                self.radar_buildings[rb] = cx
                self.radar_buildings[rb + 1] = cz
                self.radar_buildings[rb + 2] = w
                self.radar_buildings[rb + 3] = d
                count += 1

        # Monumental central horizon spire tower
        if count < MAX_BUILDINGS:
            self.buildings[count] = BuildingRec(0.0, -560.0, 38.0, 38.0, 320.0, 210.0, 6, 3)
            var rb = count * 4
            self.radar_buildings[rb] = 0.0
            self.radar_buildings[rb + 1] = -560.0
            self.radar_buildings[rb + 2] = 38.0
            self.radar_buildings[rb + 3] = 38.0
            count += 1
        self.building_count = Int32(count)

    def build_static_mesh(mut self, mesh_id: Int32) -> Int32:
        self._reset_static()
        var n_bld = Int(self.building_count)

        if mesh_id == MESH_FLOOR:
            var g_half = ARENA_HALF + 260.0
            self._add_box(0.0, -1.0, 0.0, g_half * 2.0, 2.0, g_half * 2.0)

        elif mesh_id == MESH_GRID:
            var lanes: Array[Float32, 11] = [Float32(-260.0), -160.0, -80.0, -42.0, -18.0, 0.0, 18.0, 42.0, 80.0, 160.0, 260.0]
            for li in range(11):
                var lx = lanes[li]
                var is_maj = abs(lx) == 42.0 or abs(lx) == 80.0 or lx == 0.0
                var lw = Float32(0.32) if is_maj else Float32(0.16)
                self._add_box(lx, 0.04, 0.0, lw, 0.05, ARENA_HALF * 2.1)
            var lz = -ARENA_HALF
            while lz <= ARENA_HALF + 1.0:
                self._add_box(0.0, 0.04, lz, ARENA_HALF * 2.0, 0.05, 0.22)
                lz += 120.0

        elif mesh_id == MESH_BUILDINGS:
            for bi in range(n_bld):
                var b = self.buildings[bi]
                var main_h = b.tier_h if b.tier_h > 0.0 else b.h
                self._add_box(b.x, main_h * 0.5, b.z, b.w, main_h, b.d)
                if b.tier_h > 0.0:
                    var uw = b.w * 0.64; var ud = b.d * 0.64; var uh = b.h - b.tier_h
                    self._add_box(b.x, b.tier_h + uh * 0.5, b.z, uw, uh, ud)
                if (b.flags & 2) != 0:
                    self._add_box(b.x, b.h + 19.0, b.z, 0.9, 38.0, 0.9)
            # Sweeping curved elevated sky-viaducts
            self._add_viaducts(0)

        elif mesh_id == MESH_CYAN_TRIM:
            for bi in range(n_bld):
                var b = self.buildings[bi]
                var hw = b.w * 0.5; var hd = b.d * 0.5
                var main_h = b.tier_h if b.tier_h > 0.0 else b.h
                var ox = hw + 0.09; var oz = hd + 0.09
                var mc = Int(b.mullions)
                for m in range(mc):
                    var frac = Float32(0.0) if mc <= 1 else (Float32(m) / Float32(mc - 1) - 0.5) * 0.88
                    var mx = b.x + frac * b.w
                    var mz = b.z + frac * b.d
                    # Thin outward facade vertical pinstripes (1 quad per face = 4x fewer verts!)
                    var sw = Float32(0.08)
                    self._add_quad(V3(mx - sw, 0.0, b.z + oz), V3(mx + sw, 0.0, b.z + oz), V3(mx + sw, main_h, b.z + oz), V3(mx - sw, main_h, b.z + oz), 0.0, 0.0, 1.0)
                    self._add_quad(V3(mx + sw, 0.0, b.z - oz), V3(mx - sw, 0.0, b.z - oz), V3(mx - sw, main_h, b.z - oz), V3(mx + sw, main_h, b.z - oz), 0.0, 0.0, -1.0)
                    self._add_quad(V3(b.x + ox, 0.0, mz + sw), V3(b.x + ox, 0.0, mz - sw), V3(b.x + ox, main_h, mz - sw), V3(b.x + ox, main_h, mz + sw), 1.0, 0.0, 0.0)
                    self._add_quad(V3(b.x - ox, 0.0, mz - sw), V3(b.x - ox, 0.0, mz + sw), V3(b.x - ox, main_h, mz + sw), V3(b.x - ox, main_h, mz - sw), -1.0, 0.0, 0.0)
                # Rooftop perimeter rim
                self._add_box(b.x, main_h + 0.08, b.z + oz, b.w + 0.2, 0.22, 0.18)
                self._add_box(b.x, main_h + 0.08, b.z - oz, b.w + 0.2, 0.22, 0.18)
                self._add_box(b.x + ox, main_h + 0.08, b.z, 0.18, 0.22, b.d + 0.2)
                self._add_box(b.x - ox, main_h + 0.08, b.z, 0.18, 0.22, b.d + 0.2)
            self._add_viaducts(1)

        elif mesh_id == MESH_ICE_TRIM:
            for bi in range(n_bld):
                var b = self.buildings[bi]
                var hw = b.w * 0.5; var hd = b.d * 0.5
                var main_h = b.tier_h if b.tier_h > 0.0 else b.h
                var ox = hw + 0.09; var oz = hd + 0.09
                if b.tier_h > 0.0:
                    var uw = b.w * 0.64; var ud = b.d * 0.64
                    var uhw = uw * 0.5 + 0.08; var uhd = ud * 0.5 + 0.08
                    self._add_box(b.x, b.h + 0.1, b.z + uhd, uw + 0.15, 0.24, 0.18)
                    self._add_box(b.x, b.h + 0.1, b.z - uhd, uw + 0.15, 0.24, 0.18)
                    self._add_box(b.x + uhw, b.h + 0.1, b.z, 0.18, 0.24, ud + 0.15)
                    self._add_box(b.x - uhw, b.h + 0.1, b.z, 0.18, 0.24, ud + 0.15)
                if (b.flags & 1) != 0:
                    for fi in range(2):
                        var yb = main_h * (Float32(0.34) if fi == 0 else Float32(0.68))
                        self._add_box(b.x + ox, yb, b.z, 0.14, 0.20, b.d * 0.94)
                        self._add_box(b.x - ox, yb, b.z, 0.14, 0.20, b.d * 0.94)
                        self._add_box(b.x, yb, b.z + oz, b.w * 0.94, 0.20, 0.14)
                if (b.flags & 2) != 0:
                    self._add_box(b.x, b.h + 38.8, b.z, 1.3, 1.3, 1.3)
            self._add_viaducts(2)

        elif mesh_id == MESH_ORBITAL_ARCH:
            self._add_torus(0.0, 178.0, -320.0, 142.0, 2.2, 64, 8, 0.18, 0.0)
            self._add_torus(0.0, 178.0, -320.0, 118.0, 0.9, 56, 6, 0.18, 0.0)

        elif mesh_id == MESH_JET_BODY:
            self._build_jet_body()

        elif mesh_id == MESH_JET_TRIM:
            self._build_jet_trim()

        elif mesh_id == MESH_JET_CANOPY:
            var cn = V3(0.0, 0.38, 3.1)
            var m0 = V3(0.0, 0.88, 1.15); var m1 = V3(0.50, 0.48, 1.15); var m2 = V3(-0.50, 0.48, 1.15)
            var cb = V3(0.0, 0.68, -0.65)
            self._add_tri(cn, m1, m0, 0.0, 0.0, 0.0)
            self._add_tri(cn, m0, m2, 0.0, 0.0, 0.0)
            self._add_tri(cb, m0, m1, 0.0, 0.0, 0.0)
            self._add_tri(cb, m2, m0, 0.0, 0.0, 0.0)
            self._add_quad(cn, m2, cb, m1)

        elif mesh_id == MESH_JET_THRUST:
            self._add_cone_z(-0.98, 0.0, -5.55, -4.02, 0.28, 10)
            self._add_cone_z(0.98, 0.0, -5.55, -4.02, 0.28, 10)

        elif mesh_id == MESH_SHIELD:
            self._add_torus(0.0, 0.05, 0.2, 6.7, 0.048, 40, 6, 0.0, 0.0)
            self._add_torus(0.0, 0.05, 0.2, 6.7, 0.048, 40, 6, PI * 0.5, 0.0)

        elif mesh_id == MESH_SHOCK:
            self._add_torus(0.0, 0.0, 0.0, 1.0, 0.10, 28, 8, 0.0, 0.0)

        return self.static_vert_count

    def _add_viaducts(mut self, part: Int):
        var segs = 28
        for vi in range(2):
            var zc = Float32(-60.0) if vi == 0 else Float32(-280.0)
            var rad = Float32(340.0) if vi == 0 else Float32(390.0)
            var yb = Float32(58.0) if vi == 0 else Float32(86.0)
            var a0 = Float32(-0.78) if vi == 0 else Float32(-0.75)
            var a1 = -a0
            var has_prev = False
            var prev = V3(0.0, 0.0, 0.0)
            for i in range(segs + 1):
                var t = Float32(i) / Float32(segs)
                var a = a0 + (a1 - a0) * t
                var px = sin(a) * rad
                var pz = zc - (1.0 - cos(a)) * rad * 0.55
                var py = yb + cos(a * 1.4) * 12.0
                var cur = V3(px, py, pz)
                if has_prev:
                    if part == 0:
                        self._add_beam(prev, cur, 2.4)
                    elif part == 1:
                        self._add_beam(V3(prev.x, prev.y - 2.6, prev.z), V3(cur.x, cur.y - 2.6, cur.z), 0.26)
                    else:
                        self._add_beam(V3(prev.x, prev.y + 2.5, prev.z), V3(cur.x, cur.y + 2.5, cur.z), 0.18)
                if (i % 7) == 0 and abs(px) > 85.0:
                    if part == 0:
                        self._add_box(px, py * 0.5, pz, 4.2, py, 4.2)
                    elif part == 1:
                        self._add_box(px, py * 0.5, pz + 2.2, 0.22, py, 0.22)
                prev = cur
                has_prev = True

    def _add_wing_panel(mut self, s: Float32, a: V3, b: V3, c: V3, d: V3, thk: Float32):
        var ab = V3(a.x, a.y - thk, a.z); var bb = V3(b.x, b.y - thk, b.z)
        var cb = V3(c.x, c.y - thk, c.z); var db = V3(d.x, d.y - thk, d.z)
        if s > 0.0:
            self._add_quad(a, b, c, d)
            self._add_quad(db, cb, bb, ab)
            self._add_quad(a, ab, bb, b)
            self._add_quad(c, cb, db, d)
            self._add_quad(b, bb, cb, c)
        else:
            self._add_quad(d, c, b, a)
            self._add_quad(ab, bb, cb, db)
            self._add_quad(b, bb, ab, a)
            self._add_quad(d, db, cb, c)
            self._add_quad(c, cb, bb, b)

    def _build_jet_body(mut self):
        var nose = V3(0.0, -0.02, 6.4)
        var r1: Array[V3, 5] = [V3(0.0, 0.36, 3.1), V3(0.62, 0.04, 3.1), V3(0.44, -0.22, 3.1), V3(-0.44, -0.22, 3.1), V3(-0.62, 0.04, 3.1)]
        var r2: Array[V3, 5] = [V3(0.0, 0.68, 0.2), V3(1.28, 0.12, 0.2), V3(0.92, -0.32, 0.2), V3(-0.92, -0.32, 0.2), V3(-1.28, 0.12, 0.2)]
        var r3: Array[V3, 5] = [V3(0.0, 0.44, -3.5), V3(1.35, 0.08, -3.5), V3(1.15, -0.28, -3.5), V3(-1.15, -0.28, -3.5), V3(-1.35, 0.08, -3.5)]
        var tail_c = V3(0.0, 0.06, -3.65)
        for i in range(5):
            var j = (i + 1) % 5
            self._add_tri(nose, r1[j], r1[i], 0.0, 0.0, 0.0)
            self._add_quad(r1[i], r1[j], r2[j], r2[i])
            self._add_quad(r2[i], r2[j], r3[j], r3[i])
            self._add_tri(tail_c, r3[i], r3[j], 0.0, 0.0, 0.0)
        for si in range(2):
            var s = Float32(-1.0) if si == 0 else Float32(1.0)
            var i_f = V3(s * 0.95, 0.06, 1.85); var i_b = V3(s * 1.25, 0.05, -2.95)
            var m_f = V3(s * 3.15, -0.18, -1.05); var m_b = V3(s * 2.85, -0.18, -2.65)
            var o_f = V3(s * 5.75, -0.06, -2.65); var o_b = V3(s * 5.25, -0.06, -3.55)
            self._add_wing_panel(s, i_f, m_f, m_b, i_b, 0.16)
            self._add_wing_panel(s, m_f, o_f, o_b, m_b, 0.10)
            var f_bf = V3(s * 0.92, 0.22, -1.35); var f_bb = V3(s * 1.05, 0.18, -3.65)
            var f_tf = V3(s * 1.85, 1.48, -2.75); var f_tb = V3(s * 1.92, 1.32, -3.85)
            var toff = s * 0.06
            var f_bf2 = V3(f_bf.x - toff, f_bf.y, f_bf.z); var f_bb2 = V3(f_bb.x - toff, f_bb.y, f_bb.z)
            var f_tf2 = V3(f_tf.x - toff, f_tf.y, f_tf.z); var f_tb2 = V3(f_tb.x - toff, f_tb.y, f_tb.z)
            if s > 0.0:
                self._add_quad(f_bf, f_tf, f_tb, f_bb)
                self._add_quad(f_bb2, f_tb2, f_tf2, f_bf2)
                self._add_quad(f_bf, f_bf2, f_tf2, f_tf)
                self._add_quad(f_tf, f_tf2, f_tb2, f_tb)
            else:
                self._add_quad(f_bb, f_tb, f_tf, f_bf)
                self._add_quad(f_bf2, f_tf2, f_tb2, f_bb2)
                self._add_quad(f_tf, f_tf2, f_bf2, f_bf)
                self._add_quad(f_tb, f_tb2, f_tf2, f_tf)
            self._add_box(s * 0.98, 0.0, -3.25, 0.72, 0.42, 1.65)

    def _build_jet_trim(mut self):
        for si in range(2):
            var s = Float32(-1.0) if si == 0 else Float32(1.0)
            self._add_beam(V3(0.0, 0.02, 6.35), V3(s * 0.64, 0.08, 3.1), 0.040)
            self._add_beam(V3(s * 0.64, 0.08, 3.1), V3(s * 0.96, 0.10, 1.85), 0.042)
            self._add_beam(V3(s * 0.96, 0.10, 1.85), V3(s * 3.18, -0.15, -1.05), 0.045)
            self._add_beam(V3(s * 3.18, -0.15, -1.05), V3(s * 5.78, -0.03, -2.65), 0.045)
            self._add_beam(V3(s * 5.78, -0.03, -2.65), V3(s * 5.26, -0.03, -3.56), 0.042)
            self._add_beam(V3(s * 5.26, -0.03, -3.56), V3(s * 2.86, -0.15, -2.66), 0.040)
            self._add_beam(V3(s * 2.86, -0.15, -2.66), V3(s * 1.28, 0.08, -2.96), 0.040)
            self._add_beam(V3(s * 0.92, 0.22, -1.35), V3(s * 1.85, 1.48, -2.75), 0.038)
            self._add_beam(V3(s * 1.85, 1.48, -2.75), V3(s * 1.92, 1.32, -3.85), 0.038)
            self._add_box(s * 0.98, 0.0, -4.08, 0.64, 0.30, 0.08)
        self._add_beam(V3(0.0, 0.72, 0.2), V3(0.0, 0.48, -3.55), 0.036)

    # ------------------------------------------------------------------
    # Dynamic Ribbon Index & UV Initialization (Done Once in Init!)
    # ------------------------------------------------------------------
    def _init_ribbon_topology(mut self):
        # Slot 0: Twin blazing parallel engine wake (TWIN_MAX_SAMPLES, 2 quad strips per seg)
        var ptr0 = 0
        var twin_segs = TWIN_MAX_SAMPLES - 1
        for s in range(twin_segs):
            var a = s * 4
            var b = (s + 1) * 4
            self.ribbon_idx[ptr0] = UInt32(a); self.ribbon_idx[ptr0 + 1] = UInt32(b); self.ribbon_idx[ptr0 + 2] = UInt32(b + 1)
            self.ribbon_idx[ptr0 + 3] = UInt32(a); self.ribbon_idx[ptr0 + 4] = UInt32(b + 1); self.ribbon_idx[ptr0 + 5] = UInt32(a + 1)
            self.ribbon_idx[ptr0 + 6] = UInt32(a + 2); self.ribbon_idx[ptr0 + 7] = UInt32(b + 2); self.ribbon_idx[ptr0 + 8] = UInt32(b + 3)
            self.ribbon_idx[ptr0 + 9] = UInt32(a + 2); self.ribbon_idx[ptr0 + 10] = UInt32(b + 3); self.ribbon_idx[ptr0 + 11] = UInt32(a + 3)
            ptr0 += 12
        # Zero-pad remaining indices in slot 0 (degenerate zero-area tris)
        while ptr0 < RIBBON_INDICES_PER_SLOT:
            self.ribbon_idx[ptr0] = UInt32(0)
            ptr0 += 1
        for vi in range(RIBBON_VERTS_PER_SLOT):
            self.ribbon_uv[vi * 2] = Float32(vi // 4) / Float32(max(1, twin_segs))
            self.ribbon_uv[vi * 2 + 1] = Float32(vi % 2)

        # Slots 1..11: Wide sweeping 3D translucent energy curtains (3 quad rows per seg)
        var segs = MAX_TRAIL_SAMPLES - 1
        for slot in range(1, PILOT_COUNT):
            var i_base = slot * RIBBON_INDICES_PER_SLOT
            var ptr = i_base
            for s in range(segs):
                var a = s * 4
                var b = (s + 1) * 4
                for r in range(3):
                    var a0 = a + r; var a1 = a + r + 1
                    var b0 = b + r; var b1 = b + r + 1
                    self.ribbon_idx[ptr] = UInt32(a0); self.ribbon_idx[ptr + 1] = UInt32(b0); self.ribbon_idx[ptr + 2] = UInt32(b1)
                    self.ribbon_idx[ptr + 3] = UInt32(a0); self.ribbon_idx[ptr + 4] = UInt32(b1); self.ribbon_idx[ptr + 5] = UInt32(a1)
                    ptr += 6
            var u_base = slot * RIBBON_VERTS_PER_SLOT * 2
            for vi in range(RIBBON_VERTS_PER_SLOT):
                self.ribbon_uv[u_base + vi * 2] = Float32(vi // 4) / Float32(segs)
                self.ribbon_uv[u_base + vi * 2 + 1] = Float32(vi % 4) / Float32(3.0)

    # ------------------------------------------------------------------
    # Pilot Spawning, Prewarm, Flight Physics, AI & Collisions (Pure Mojo!)
    # ------------------------------------------------------------------
    @always_inline
    def _trail_get(self, pid: Int, idx: Int) -> TrailPt:
        var p = self.pilots[pid]
        var ring_i = (Int(p.trail_head) + idx) % MAX_TRAIL_SAMPLES
        return self.trails[pid * MAX_TRAIL_SAMPLES + ring_i]

    @always_inline
    def _trail_set_tip(mut self, pid: Int, pt: TrailPt):
        var p = self.pilots[pid]
        if p.trail_count <= 0:
            return
        var ring_i = (Int(p.trail_head) + Int(p.trail_count) - 1) % MAX_TRAIL_SAMPLES
        self.trails[pid * MAX_TRAIL_SAMPLES + ring_i] = pt

    def _trail_push(mut self, pid: Int, pt: TrailPt):
        var p = self.pilots[pid]
        if Int(p.trail_count) < MAX_TRAIL_SAMPLES:
            var ring_i = (Int(p.trail_head) + Int(p.trail_count)) % MAX_TRAIL_SAMPLES
            self.trails[pid * MAX_TRAIL_SAMPLES + ring_i] = pt
            self.pilots[pid].trail_count += 1
        else:
            var ring_i = Int(p.trail_head)
            self.trails[pid * MAX_TRAIL_SAMPLES + ring_i] = pt
            self.pilots[pid].trail_head = Int32((ring_i + 1) % MAX_TRAIL_SAMPLES)

    def _trail_pop_front(mut self, pid: Int):
        if self.pilots[pid].trail_count <= 0:
            return
        self.pilots[pid].trail_head = Int32((Int(self.pilots[pid].trail_head) + 1) % MAX_TRAIL_SAMPLES)
        self.pilots[pid].trail_count -= 1

    def _init_pilots(mut self):
        for i in range(PILOT_COUNT):
            var p = PilotRec()
            var angle = Float32(i) / Float32(PILOT_COUNT) * TWO_PI
            var radius = Float32(105.0) + Float32(i % 3) * 58.0
            if i == 0:
                p.x = 0.0; p.y = 9.5; p.z = 390.0; p.yaw = PI; p.pitch = 0.0; p.roll = 0.0
                p.speed = 104.0; p.boosting = 1; p.shield_timer = 1.1
            elif i == 1:
                p.x = -68.0; p.y = 66.0; p.z = 195.0; p.yaw = PI * 0.80; p.pitch = -0.22; p.roll = 0.62
                p.speed = BASE_SPEED + 6.0
            elif i == 2:
                p.x = 72.0; p.y = 72.0; p.z = 175.0; p.yaw = -PI * 0.82; p.pitch = -0.24; p.roll = -0.62
                p.speed = BASE_SPEED + 12.0
            elif i == 3:
                p.x = -52.0; p.y = 42.0; p.z = 25.0; p.yaw = PI * 0.68
                p.speed = BASE_SPEED + 18.0
            elif i == 4:
                p.x = 56.0; p.y = 34.0; p.z = -30.0; p.yaw = -PI * 0.76
                p.speed = BASE_SPEED
            elif i == 5:
                p.x = -34.0; p.y = 28.0; p.z = 85.0; p.yaw = PI * 0.92
                p.speed = BASE_SPEED + 6.0
            else:
                p.x = cos(angle) * radius; p.z = sin(angle) * radius - 55.0
                p.y = 20.0 + Float32(i % 4) * 14.0
                p.yaw = _wrap_angle(angle + PI * 0.62)
                p.speed = BASE_SPEED + Float32(i % 4) * 6.0
            p.last_tx = p.x; p.last_ty = p.y; p.last_tz = p.z
            p.ai_target = Int32((i + 3) % PILOT_COUNT)
            p.ai_bias = (Float32(1.0) if (i % 2) == 0 else Float32(-1.0)) * (Float32(0.38) + Float32(i % 5) * 0.12)
            p.ai_alt = Float32(14.0) + Float32(i % 5) * 10.5
            p.ai_timer = Float32(1.0) + Float32(i % 4) * 0.8
            self.pilots[i] = p

    def _respawn_pilot(mut self, pid: Int):
        var a = _rng_next(self.rng_state) * TWO_PI
        var r = Float32(120.0) + _rng_next(self.rng_state) * 190.0
        var px = cos(a) * r
        var pz = sin(a) * r
        var py = Float32(22.0) + _rng_next(self.rng_state) * 28.0
        self.pilots[pid].x = px
        self.pilots[pid].y = py
        self.pilots[pid].z = pz
        self.pilots[pid].yaw = _wrap_angle(a + PI * 0.75)
        self.pilots[pid].pitch = 0.0
        self.pilots[pid].roll = 0.0
        self.pilots[pid].speed = BASE_SPEED
        self.pilots[pid].hull = 100.0
        self.pilots[pid].energy = 100.0
        self.pilots[pid].alive = 1
        self.pilots[pid].respawn_timer = 0.0
        self.pilots[pid].shield_timer = 1.4
        self.pilots[pid].invuln_timer = 2.0
        self.pilots[pid].trail_head = 0
        self.pilots[pid].trail_count = 0
        self.pilots[pid].last_tx = px
        self.pilots[pid].last_ty = py
        self.pilots[pid].last_tz = pz

    def _push_kill_feed(mut self, killer_id: Int32, victim_id: Int32, reason: Int32):
        # Shift down to keep latest 5 events
        var lim = min(Int(self.kill_feed_count), MAX_KILL_FEED - 1)
        var k = lim
        while k > 0:
            var dst = k * 4
            var src = (k - 1) * 4
            self.kill_feed[dst] = self.kill_feed[src]
            self.kill_feed[dst + 1] = self.kill_feed[src + 1]
            self.kill_feed[dst + 2] = self.kill_feed[src + 2]
            self.kill_feed[dst + 3] = self.kill_feed[src + 3]
            k -= 1
        self.event_seq += 1
        self.kill_feed[0] = killer_id
        self.kill_feed[1] = victim_id
        self.kill_feed[2] = reason
        self.kill_feed[3] = self.event_seq
        if Int(self.kill_feed_count) < MAX_KILL_FEED:
            self.kill_feed_count += 1

    def _kill_pilot(mut self, victim: Int, killer: Int, reason: Int32):
        if self.pilots[victim].alive == 0:
            return
        self.pilots[victim].alive = 0
        self.pilots[victim].hull = 0.0
        self.pilots[victim].deaths += 1
        self.pilots[victim].respawn_timer = RESPAWN_TIME
        if killer >= 0 and killer != victim:
            self.pilots[killer].kills += 1
            self._push_kill_feed(Int32(killer), Int32(victim), reason)
        else:
            self._push_kill_feed(Int32(-1), Int32(victim), reason)

        # Spawn explosion shockwave ring
        for ei in range(MAX_EXPLOSIONS):
            if self.explosions[ei].active == 0:
                var col = _pilot_color(victim)
                self.explosions[ei] = ExplosionRec(
                    1, self.pilots[victim].x, self.pilots[victim].y, self.pilots[victim].z,
                    col.x, col.y, col.z, 0.0, 0.85,
                )
                break

        if victim == 0:
            self.last_event_type = 3
            self.last_event_victim = 0
        elif killer == 0:
            self.last_event_type = 2
            self.last_event_victim = Int32(victim)
        else:
            self.last_event_type = 4
            self.last_event_victim = Int32(victim)

    def init(mut self, seed: UInt32, demo_mode: Int32):
        self.rng_state = seed if seed != UInt32(0) else UInt32(77123)
        self.time = 0.0
        self.demo_autopilot = demo_mode
        self.camera_mode = 0
        self.kill_feed_count = 0
        self.event_seq = 0
        self.last_event_type = 0
        self.last_event_victim = -1
        self.explosion_count = 0
        for ei in range(MAX_EXPLOSIONS):
            self.explosions[ei] = ExplosionRec()
        for li in range(MAX_LIGHTS * 16):
            self.lights[li] = 0.0

        self._generate_city_layout(UInt32(50537))
        self._init_ribbon_topology()
        self._init_pilots()

        # Pre-warm 1.9 seconds @ 60 Hz so frame 1 is alive with sweeping ribbons!
        var saved_demo = self.demo_autopilot
        self.demo_autopilot = 1
        for _ in range(114):
            self._step_sim(Float32(1.0 / 60.0), 0.0, 0.0, 0, True)
        self.demo_autopilot = saved_demo

        # Ready player 0 cleanly
        self.pilots[0].alive = 1
        self.pilots[0].hull = 100.0
        self.pilots[0].energy = 82.0
        self.pilots[0].shield_timer = 0.85
        self.pilots[0].invuln_timer = 1.2

        # Seed 2 lively arcade kill-feed entries (KITE > AXIOM, ECHO > VEGA)
        self.kill_feed_count = 0
        self._push_kill_feed(5, 6, REASON_WAKE)
        self._push_kill_feed(3, 4, REASON_WAKE)
        self.pilots[3].kills = 1; self.pilots[4].deaths = 1
        self.pilots[5].kills = 1; self.pilots[6].deaths = 1
        self.last_event_type = 0

        # Initialize chase camera behind FLINT-1
        var b0 = _jet_basis(self.pilots[0].yaw, self.pilots[0].pitch, self.pilots[0].roll)
        self.cam_eye_x = self.pilots[0].x - b0.forward.x * 18.5 + b0.up.x * 4.2
        self.cam_eye_y = max(Float32(3.2), self.pilots[0].y - b0.forward.y * 18.5 + b0.up.y * 4.2)
        self.cam_eye_z = self.pilots[0].z - b0.forward.z * 18.5 + b0.up.z * 4.2
        self.cam_tgt_x = self.pilots[0].x + b0.forward.x * 65.0
        self.cam_tgt_y = self.pilots[0].y + b0.forward.y * 65.0 + 7.5
        self.cam_tgt_z = self.pilots[0].z + b0.forward.z * 65.0
        self.cam_up_x = 0.0; self.cam_up_y = 1.0; self.cam_up_z = 0.0

        self._pack_frame_outputs(Float32(1.0 / 60.0), Float32(1280.0 / 720.0))

    def _compute_ai_ctrl(mut self, pid: Int, dt: Float32) -> Tuple[Float32, Float32, Int32, Int32]:
        self.pilots[pid].ai_timer -= dt
        if self.pilots[pid].ai_timer <= 0.0:
            self.pilots[pid].ai_timer = Float32(1.8) + _rng_next(self.rng_state) * 2.4
            var tgt = Int(_rng_next(self.rng_state) * Float32(PILOT_COUNT)) % PILOT_COUNT
            if tgt == pid:
                tgt = (pid + 1) % PILOT_COUNT
            self.pilots[pid].ai_target = Int32(tgt)
            self.pilots[pid].ai_alt = Float32(14.0) + _rng_next(self.rng_state) * 48.0
            var sgn = Float32(-1.0) if _rng_next(self.rng_state) < 0.5 else Float32(1.0)
            self.pilots[pid].ai_bias = sgn * (Float32(0.25) + _rng_next(self.rng_state) * 0.45)

        var p = self.pilots[pid]
        var basis = _jet_basis(p.yaw, p.pitch, 0.0)
        var fx = basis.forward.x
        var fz = basis.forward.z

        var steer_yaw = p.ai_bias * 0.25
        var steer_pitch = _clamp((p.ai_alt - p.y) * 0.045, -0.75, 0.75)
        var want_boost = Int32(0)
        var want_shield = Int32(0)

        var margin = ARENA_HALF - 145.0
        if abs(p.x) > margin or abs(p.z) > margin:
            var to_c = atan2(-p.x, -p.z)
            steer_yaw = _clamp(_wrap_angle(to_c - p.yaw) * 2.2, -1.0, 1.0)
        else:
            var tid = Int(p.ai_target)
            if self.pilots[tid].alive != 0:
                var t = self.pilots[tid]
                var lx = t.x + sin(t.yaw) * 42.0
                var lz = t.z + cos(t.yaw) * 42.0
                var des = atan2(lx - p.x, lz - p.z)
                steer_yaw = _clamp(_wrap_angle(des - p.yaw) * 1.45, -1.0, 1.0)
                steer_pitch = _clamp((t.y + 4.0 - p.y) * 0.04, -0.7, 0.7)
                var dist = sqrt((lx - p.x) * (lx - p.x) + (lz - p.z) * (lz - p.z))
                if dist > 70.0 and dist < 210.0 and p.energy > 45.0:
                    want_boost = 1

        # Dual look-ahead skyscraper avoidance (42m near + 88m far)
        var n_bld = Int(self.building_count)
        var avoided = False
        for di in range(2):
            if avoided:
                break
            var ld = Float32(42.0) if di == 0 else Float32(88.0)
            var lx = p.x + fx * ld
            var lz = p.z + fz * ld
            for bi in range(n_bld):
                var b = self.buildings[bi]
                if p.y > b.h + 10.0:
                    continue
                if abs(lx - b.x) < b.w * 0.5 + 26.0 and abs(lz - b.z) < b.d * 0.5 + 26.0:
                    var side = (b.x - p.x) * (-fz) + (b.z - p.z) * fx
                    steer_yaw = Float32(-1.0) if side >= 0.0 else Float32(1.0)
                    steer_pitch = max(steer_pitch, Float32(0.55))
                    avoided = True
                    break

        if p.near_hazard < 16.0 and p.shield_timer <= 0.0 and p.energy >= SHIELD_ENERGY_COST:
            want_shield = 1

        # Demo autopilot: roar sleek and low down the grand central canyon!
        if pid == 0 and self.demo_autopilot != 0:
            var goal_x = sin(self.time * 0.55) * 16.0
            var goal_z = (p.z - 180.0) if p.z > -380.0 else Float32(340.0)
            var goal_y = Float32(8.5) + sin(self.time * 0.7) * 2.5
            var des = atan2(goal_x - p.x, goal_z - p.z)
            steer_yaw = _clamp(_wrap_angle(des - p.yaw) * 1.4, -0.55, 0.55)
            steer_pitch = _clamp((goal_y - p.y) * 0.08, -0.32, 0.32)
            want_boost = Int32(1) if (sin(self.time * 0.8) > -0.65 and p.energy > 18.0) else Int32(0)
            for di in range(2):
                var ld = Float32(45.0) if di == 0 else Float32(90.0)
                var clx = p.x + fx * ld; var clz = p.z + fz * ld
                for bi in range(n_bld):
                    var b = self.buildings[bi]
                    if p.y > b.h + 10.0:
                        continue
                    if abs(clx - b.x) < b.w * 0.5 + 28.0 and abs(clz - b.z) < b.d * 0.5 + 28.0:
                        var side = (b.x - p.x) * (-fz) + (b.z - p.z) * fx
                        steer_yaw = Float32(-1.0) if side >= 0.0 else Float32(1.0)
                        steer_pitch = Float32(0.5)
                        break

        return (steer_yaw, steer_pitch, want_boost, want_shield)

    def _step_sim(mut self, dt_in: Float32, yaw_in: Float32, pitch_in: Float32, flags: Int32, is_prewarm: Bool):
        var dt = min(dt_in, Float32(0.05))
        if dt < Float32(0.0005):
            dt = Float32(0.0005)
        var prev_t = self.time
        self.time += dt
        if not is_prewarm:
            self.last_event_type = 0
            self.last_event_victim = -1

        # Update explosion shockwaves
        for ei in range(MAX_EXPLOSIONS):
            if self.explosions[ei].active != 0:
                self.explosions[ei].age += dt
                if self.explosions[ei].age >= self.explosions[ei].max_age:
                    self.explosions[ei].active = 0

        var in_boost = (flags & 1) != 0
        var in_brake = (flags & 2) != 0
        var in_shield = (flags & 4) != 0

        for i in range(PILOT_COUNT):
            if self.pilots[i].alive == 0:
                self.pilots[i].respawn_timer -= dt
                if self.pilots[i].trail_count > 0 and Int(floor(self.time * 30.0)) != Int(floor(prev_t * 30.0)):
                    self._trail_pop_front(i)
                if self.pilots[i].respawn_timer <= 0.0:
                    self._respawn_pilot(i)
                continue

            if self.pilots[i].shield_timer > 0.0:
                self.pilots[i].shield_timer = max(Float32(0.0), self.pilots[i].shield_timer - dt)
            if self.pilots[i].invuln_timer > 0.0:
                self.pilots[i].invuln_timer = max(Float32(0.0), self.pilots[i].invuln_timer - dt)

            if self.pilots[i].is_remote != 0:
                var lerp = Float32(1.0) - exp(-dt * 14.0)
                self.pilots[i].x += (self.pilots[i].net_x - self.pilots[i].x) * lerp
                self.pilots[i].y += (self.pilots[i].net_y - self.pilots[i].y) * lerp
                self.pilots[i].z += (self.pilots[i].net_z - self.pilots[i].z) * lerp
                self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw + _wrap_angle(self.pilots[i].net_yaw - self.pilots[i].yaw) * lerp)
                self.pilots[i].pitch += (self.pilots[i].net_pitch - self.pilots[i].pitch) * lerp
                self.pilots[i].roll += (self.pilots[i].net_roll - self.pilots[i].roll) * lerp
                self.pilots[i].speed += (self.pilots[i].net_speed - self.pilots[i].speed) * lerp
                self.pilots[i].boosting = Int32(1) if (self.pilots[i].net_flags & 1) != 0 else Int32(0)
                if (self.pilots[i].net_flags & 2) != 0:
                    self.pilots[i].shield_timer = max(self.pilots[i].shield_timer, Float32(0.25))
                else:
                    self.pilots[i].shield_timer = 0.0
            else:
                var sy: Float32
                var sp: Float32
                var want_b: Bool
                var want_br: Bool
                var want_sh: Bool
                if i == 0 and self.demo_autopilot == 0:
                    sy = yaw_in; sp = pitch_in; want_b = in_boost; want_br = in_brake; want_sh = in_shield
                else:
                    var ai = self._compute_ai_ctrl(i, dt)
                    sy = ai[0]; sp = ai[1]; want_b = ai[2] != 0; want_br = False; want_sh = ai[3] != 0

                if want_sh and self.pilots[i].shield_timer <= 0.0 and self.pilots[i].energy >= SHIELD_ENERGY_COST:
                    self.pilots[i].shield_timer = SHIELD_DURATION
                    self.pilots[i].energy -= SHIELD_ENERGY_COST
                    if i == 0 and not is_prewarm:
                        self.last_event_type = 1

                var can_boost = want_b and self.pilots[i].energy > 3.0
                self.pilots[i].boosting = Int32(1) if can_boost else Int32(0)
                if can_boost:
                    self.pilots[i].energy = max(Float32(0.0), self.pilots[i].energy - 24.0 * dt)
                else:
                    self.pilots[i].energy = min(Float32(100.0), self.pilots[i].energy + 16.5 * dt)

                var tgt_spd = BOOST_SPEED if can_boost else (MIN_SPEED if want_br else BASE_SPEED)
                self.pilots[i].speed += (tgt_spd - self.pilots[i].speed) * min(Float32(1.0), dt * 5.2)

                var turn_rate = Float32(1.55) if can_boost else Float32(1.95)
                self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw - sy * turn_rate * dt)
                var next_p = _clamp(self.pilots[i].pitch + sp * 1.45 * dt, -0.68, 0.72)
                if abs(sp) < 0.05:
                    self.pilots[i].pitch = next_p * exp(-dt * 1.8)
                else:
                    self.pilots[i].pitch = next_p
                var tgt_roll = _clamp(sy * 0.92, -1.05, 1.05)
                self.pilots[i].roll += (tgt_roll - self.pilots[i].roll) * min(Float32(1.0), dt * 8.0)

                var b = _jet_basis(self.pilots[i].yaw, self.pilots[i].pitch, self.pilots[i].roll)
                self.pilots[i].x += b.forward.x * self.pilots[i].speed * dt
                self.pilots[i].y += b.forward.y * self.pilots[i].speed * dt
                self.pilots[i].z += b.forward.z * self.pilots[i].speed * dt

                if self.pilots[i].y < 5.5:
                    self.pilots[i].y = 5.5
                    if self.pilots[i].pitch < 0.0:
                        self.pilots[i].pitch *= 0.4
                elif self.pilots[i].y > 165.0:
                    self.pilots[i].y = 165.0
                    if self.pilots[i].pitch > 0.0:
                        self.pilots[i].pitch *= 0.4

                var lim = ARENA_HALF - 20.0
                if self.pilots[i].x > lim:
                    self.pilots[i].x = lim; self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw + 0.35)
                if self.pilots[i].x < -lim:
                    self.pilots[i].x = -lim; self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw - 0.35)
                if self.pilots[i].z > lim:
                    self.pilots[i].z = lim; self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw + 0.35)
                if self.pilots[i].z < -lim:
                    self.pilots[i].z = -lim; self.pilots[i].yaw = _wrap_angle(self.pilots[i].yaw + 0.35)

            # Record banked 3D light-wake trail sample
            var basis = _jet_basis(self.pilots[i].yaw, self.pilots[i].pitch, self.pilots[i].roll)
            var back_d = Float32(4.35) if i == 0 else Float32(5.6)
            var tx = self.pilots[i].x - basis.forward.x * back_d
            var ty = self.pilots[i].y - basis.forward.y * back_d
            var tz = self.pilots[i].z - basis.forward.z * back_d
            var ddx = tx - self.pilots[i].last_tx
            var ddy = ty - self.pilots[i].last_ty
            var ddz = tz - self.pilots[i].last_tz
            var dist = sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
            var pt = TrailPt(tx, ty, tz, basis.up.x, basis.up.y, basis.up.z, basis.right.x, basis.right.y, basis.right.z, RIBBON_HALF_H)
            if self.pilots[i].trail_count == 0 or dist >= TRAIL_SAMPLE_DIST:
                self._trail_push(i, pt)
                self.pilots[i].last_tx = tx; self.pilots[i].last_ty = ty; self.pilots[i].last_tz = tz
            else:
                self._trail_set_tip(i, pt)

        if not is_prewarm:
            self._resolve_collisions()

    def _resolve_collisions(mut self):
        var hit_r2 = RIBBON_HIT_RADIUS * RIBBON_HIT_RADIUS
        var n_bld = Int(self.building_count)
        for i in range(PILOT_COUNT):
            if self.pilots[i].alive == 0:
                continue
            self.pilots[i].near_hazard = 999.0
            var shielded = self.pilots[i].shield_timer > 0.0 or self.pilots[i].invuln_timer > 0.0

            # Building AABB collision
            for bi in range(n_bld):
                var b = self.buildings[bi]
                if self.pilots[i].y > b.h + 1.5:
                    continue
                var hw = b.w * 0.5 + 2.2; var hd = b.d * 0.5 + 2.2
                if abs(self.pilots[i].x - b.x) < hw and abs(self.pilots[i].z - b.z) < hd:
                    if shielded:
                        if abs(self.pilots[i].x - b.x) > abs(self.pilots[i].z - b.z):
                            self.pilots[i].x = b.x + (hw + 2.5 if self.pilots[i].x >= b.x else -(hw + 2.5))
                        else:
                            self.pilots[i].z = b.z + (hd + 2.5 if self.pilots[i].z >= b.z else -(hd + 2.5))
                    else:
                        self._kill_pilot(i, -1, REASON_TOWER)
                        break
            if self.pilots[i].alive == 0:
                continue

            # Light-wake ribbon collision
            var ppos = V3(self.pilots[i].x, self.pilots[i].y, self.pilots[i].z)
            for j in range(PILOT_COUNT):
                var tcnt = Int(self.pilots[j].trail_count)
                var max_k = (tcnt - 10) if i == j else (tcnt - 2)
                if max_k < 1:
                    continue
                var k = 0
                while k < max_k:
                    var a = self._trail_get(j, k)
                    var b = self._trail_get(j, min(max_k, k + 2))
                    if abs(ppos.y - a.y) <= 9.0 or abs(ppos.y - b.y) <= 9.0:
                        var d2 = _dist_sq_point_seg(ppos, V3(a.x, a.y, a.z), V3(b.x, b.y, b.z))
                        if d2 < self.pilots[i].near_hazard * self.pilots[i].near_hazard:
                            self.pilots[i].near_hazard = sqrt(d2)
                        if d2 < hit_r2 and not shielded:
                            if j != i:
                                self._kill_pilot(i, j, REASON_WAKE)
                            else:
                                self._kill_pilot(i, -1, REASON_SELF)
                            break
                    k += 2
                if self.pilots[i].alive == 0:
                    break

    # ------------------------------------------------------------------
    # Dynamic 3D Ribbons, Matrices, Lights & WebGPU Camera Packing (Mojo!)
    # ------------------------------------------------------------------
    def _update_twin_engine_wake(mut self):
        var p = self.pilots[0]
        var total = Int(p.trail_count)
        var col = _pilot_color(0)
        if total < 2:
            self.ribbon_active[0] = 0
            return
        self.ribbon_active[0] = 1
        var start_i = max(0, total - TWIN_MAX_SAMPLES)
        var count = total - start_i
        var sep = Float32(1.02)
        var hw = Float32(0.52) if p.boosting != 0 else Float32(0.36)
        var offs: Array[Float32, 4] = [-sep - hw, -sep + hw, sep - hw, sep + hw]

        for s in range(TWIN_MAX_SAMPLES):
            var si = (start_i + s) if s < count else (total - 1)
            var pt = self._trail_get(0, si)
            var age_f = Float32(s) / Float32(max(1, count - 1))
            var fade = pow(age_f, Float32(1.35))
            var collapsed = s >= count
            var bv = s * 4
            for k in range(4):
                var vi = bv + k
                var p3 = vi * 3
                var c4 = vi * 4
                var o = offs[k]
                self.ribbon_pos[p3] = pt.x + pt.rx * o
                self.ribbon_pos[p3 + 1] = pt.y + pt.ry * o
                self.ribbon_pos[p3 + 2] = pt.z + pt.rz * o
                self.ribbon_norm[p3] = pt.ux
                self.ribbon_norm[p3 + 1] = pt.uy
                self.ribbon_norm[p3 + 2] = pt.uz
                self.ribbon_col[c4] = _u8_clamp((col.x * 0.55 + 0.45) * 255.0)
                self.ribbon_col[c4 + 1] = _u8_clamp((col.y * 0.65 + 0.35) * 255.0)
                self.ribbon_col[c4 + 2] = _u8_clamp((col.z * 0.65 + 0.35) * 255.0)
                self.ribbon_col[c4 + 3] = UInt8(0) if collapsed else _u8_clamp(248.0 * fade)

    def _update_rival_ribbon(mut self, slot: Int):
        var count = Int(self.pilots[slot].trail_count)
        if count < 2:
            self.ribbon_active[slot] = 0
            return
        self.ribbon_active[slot] = 1
        var col = _pilot_color(slot)
        var h_frac: Array[Float32, 4] = [Float32(1.0), 0.84, -0.84, -1.0]
        var row_a: Array[Float32, 4] = [Float32(255.0), 86.0, 86.0, 255.0]
        var row_br: Array[Float32, 4] = [Float32(1.45), 0.85, 0.85, 1.45]
        var v_base = slot * RIBBON_VERTS_PER_SLOT

        for s in range(MAX_TRAIL_SAMPLES):
            var si = s if s < count else (count - 1)
            var pt = self._trail_get(slot, si)
            var age_f = Float32(si) / Float32(max(1, count - 1))
            var tail_fade = min(Float32(1.0), age_f * 3.2)
            var from_tip = (count - 1) - si
            var tip_taper = Float32(0.16) if from_tip == 0 else (Float32(0.56) if from_tip == 1 else (Float32(0.86) if from_tip == 2 else Float32(1.0)))
            var hh = pt.half_h * (Float32(0.35) + Float32(0.65) * pow(age_f, Float32(0.38))) * tip_taper

            var prev = self._trail_get(slot, max(0, si - 1))
            var next = self._trail_get(slot, min(count - 1, si + 1))
            var tx = next.x - prev.x; var ty = next.y - prev.y; var tz = next.z - prev.z
            var n = _cross(V3(tx, ty, tz), V3(pt.ux, pt.uy, pt.uz)).normalized()
            var collapsed = s >= count
            var bv = v_base + s * 4
            for k in range(4):
                var vi = bv + k
                var p3 = vi * 3
                var c4 = vi * 4
                var off = h_frac[k] * hh
                self.ribbon_pos[p3] = pt.x + pt.ux * off
                self.ribbon_pos[p3 + 1] = pt.y + pt.uy * off
                self.ribbon_pos[p3 + 2] = pt.z + pt.uz * off
                self.ribbon_norm[p3] = n.x; self.ribbon_norm[p3 + 1] = n.y; self.ribbon_norm[p3 + 2] = n.z
                var br = row_br[k]
                var ew = Float32(0.35) if (k == 0 or k == 3) else Float32(0.0)
                self.ribbon_col[c4] = _u8_clamp(min(Float32(1.0), col.x * br + ew) * 255.0)
                self.ribbon_col[c4 + 1] = _u8_clamp(min(Float32(1.0), col.y * br + ew) * 255.0)
                self.ribbon_col[c4 + 2] = _u8_clamp(min(Float32(1.0), col.z * br + ew) * 255.0)
                self.ribbon_col[c4 + 3] = UInt8(0) if collapsed else _u8_clamp(row_a[k] * tail_fade)

    def _pack_frame_outputs(mut self, dt: Float32, aspect: Float32):
        # 1. Spring-damped chase camera behind FLINT-1 + WebGPU ViewProj matrix
        var p0 = self.pilots[0]
        var b0 = _jet_basis(p0.yaw, p0.pitch, p0.roll)
        var cam_back = (Float32(14.0) if self.camera_mode == 1 else (Float32(27.0) if self.camera_mode == 2 else Float32(18.5))) + (Float32(2.5) if p0.boosting != 0 else Float32(0.0))
        var cam_lift = Float32(3.4) if self.camera_mode == 1 else (Float32(7.2) if self.camera_mode == 2 else Float32(4.2))
        var dex = p0.x - b0.forward.x * cam_back + b0.up.x * cam_lift
        var dey = max(Float32(3.2), p0.y - b0.forward.y * cam_back + b0.up.y * cam_lift)
        var dez = p0.z - b0.forward.z * cam_back + b0.up.z * cam_lift
        var dtx = p0.x + b0.forward.x * 65.0
        var dty = p0.y + b0.forward.y * 65.0 + 7.5
        var dtz = p0.z + b0.forward.z * 65.0
        var dux = b0.up.x * 0.32; var duy = 0.68 + b0.up.y * 0.32; var duz = b0.up.z * 0.32

        var kc = Float32(1.0) - exp(-dt * 11.5)
        var ku = Float32(1.0) - exp(-dt * 7.0)
        self.cam_eye_x += (dex - self.cam_eye_x) * kc
        self.cam_eye_y += (dey - self.cam_eye_y) * kc
        self.cam_eye_z += (dez - self.cam_eye_z) * kc
        self.cam_tgt_x += (dtx - self.cam_tgt_x) * kc
        self.cam_tgt_y += (dty - self.cam_tgt_y) * kc
        self.cam_tgt_z += (dtz - self.cam_tgt_z) * kc
        self.cam_up_x += (dux - self.cam_up_x) * ku
        self.cam_up_y += (duy - self.cam_up_y) * ku
        self.cam_up_z += (duz - self.cam_up_z) * ku

        var eye = V3(self.cam_eye_x, self.cam_eye_y, self.cam_eye_z)
        var fwd = (V3(self.cam_tgt_x, self.cam_tgt_y, self.cam_tgt_z) - eye).normalized()
        var right = _cross(fwd, V3(self.cam_up_x, self.cam_up_y, self.cam_up_z)).normalized()
        var up = _cross(right, fwd)

        var fov = (Float32(68.0) if self.camera_mode == 2 else Float32(62.0)) + (Float32(7.5) if p0.boosting != 0 else Float32(0.0))
        var tan_h = tan(fov * PI / Float32(360.0))
        var sx = Float32(1.0) / (tan_h * max(Float32(0.25), aspect))
        var sy = Float32(1.0) / tan_h
        var dr = -(eye.x * right.x + eye.y * right.y + eye.z * right.z)
        var du = -(eye.x * up.x + eye.y * up.y + eye.z * up.z)
        var df = -(eye.x * fwd.x + eye.y * fwd.y + eye.z * fwd.z)
        var near_p = Float32(0.5); var far_p = Float32(1900.0)
        var za = far_p / (far_p - near_p)
        var zb = (-near_p * far_p) / (far_p - near_p)

        self.camera_buf[0] = right.x * sx; self.camera_buf[1] = up.x * sy; self.camera_buf[2] = fwd.x * za; self.camera_buf[3] = fwd.x
        self.camera_buf[4] = right.y * sx; self.camera_buf[5] = up.y * sy; self.camera_buf[6] = fwd.y * za; self.camera_buf[7] = fwd.y
        self.camera_buf[8] = right.z * sx; self.camera_buf[9] = up.z * sy; self.camera_buf[10] = fwd.z * za; self.camera_buf[11] = fwd.z
        self.camera_buf[12] = dr * sx;     self.camera_buf[13] = du * sy;  self.camera_buf[14] = df * za + zb; self.camera_buf[15] = df
        self.camera_buf[16] = eye.x;   self.camera_buf[17] = eye.y;   self.camera_buf[18] = eye.z
        self.camera_buf[19] = fwd.x;   self.camera_buf[20] = fwd.y;   self.camera_buf[21] = fwd.z
        self.camera_buf[22] = right.x; self.camera_buf[23] = right.y; self.camera_buf[24] = right.z
        self.camera_buf[25] = up.x;    self.camera_buf[26] = up.y;    self.camera_buf[27] = up.z
        self.camera_buf[28] = tan_h;   self.camera_buf[29] = fov;     self.camera_buf[30] = self.time

        # 2. Pack all 12 pilot transforms, lights, HUD records, radar trails & 3D ribbons!
        var alive_n = 0
        for i in range(PILOT_COUNT):
            var p = self.pilots[i]
            var col = _pilot_color(i)
            var lo = i * 16
            if p.alive != 0:
                alive_n += 1
                var b = _jet_basis(p.yaw, p.pitch, p.roll)
                _write_mat12(self.jet_mats, i, p.x, p.y, p.z, b, 1.0, 1.0, 1.0)
                var tl = Float32(2.15) if p.boosting != 0 else Float32(1.05)
                _write_mat12(self.thrust_mats, i, p.x, p.y, p.z, b, 1.0, 1.0, tl)
                self.lights[lo] = p.x - b.forward.x * 5.0
                self.lights[lo + 1] = p.y
                self.lights[lo + 2] = p.z - b.forward.z * 5.0
                self.lights[lo + 3] = Float32(95.0) if p.boosting != 0 else Float32(68.0)
                self.lights[lo + 4] = col.x; self.lights[lo + 5] = col.y; self.lights[lo + 6] = col.z
                self.lights[lo + 7] = Float32(9.5) if p.boosting != 0 else Float32(5.8)
            else:
                self.lights[lo + 7] = 0.0
            self.lights[lo + 8] = 0.0; self.lights[lo + 9] = -1.0; self.lights[lo + 10] = 0.0; self.lights[lo + 11] = 0.0

            # HUD telemetry row
            var ho = i * 16
            self.pilot_hud[ho] = Float32(p.alive)
            self.pilot_hud[ho + 1] = p.x; self.pilot_hud[ho + 2] = p.y; self.pilot_hud[ho + 3] = p.z
            self.pilot_hud[ho + 4] = p.yaw; self.pilot_hud[ho + 5] = p.pitch; self.pilot_hud[ho + 6] = p.roll
            self.pilot_hud[ho + 7] = p.speed * SPEED_TO_KMH
            self.pilot_hud[ho + 8] = p.hull; self.pilot_hud[ho + 9] = p.energy
            self.pilot_hud[ho + 10] = Float32(p.boosting)
            self.pilot_hud[ho + 11] = p.shield_timer
            self.pilot_hud[ho + 12] = Float32(p.kills); self.pilot_hud[ho + 13] = Float32(p.deaths)
            self.pilot_hud[ho + 14] = p.near_hazard
            self.pilot_hud[ho + 15] = p.respawn_timer if p.alive == 0 else Float32(p.is_remote)

            # Compact radar trail XY
            var tc = Int(p.trail_count)
            self.radar_trail_counts[i] = p.trail_count
            var rt_base = i * MAX_TRAIL_SAMPLES * 2
            for k in range(tc):
                var tp = self._trail_get(i, k)
                self.radar_trails[rt_base + k * 2] = tp.x
                self.radar_trails[rt_base + k * 2 + 1] = tp.z

            if i == 0:
                self._update_twin_engine_wake()
            else:
                self._update_rival_ribbon(i)

        self.camera_buf[31] = Float32(alive_n)

        # 3. Pack 8 pulsing canyon boulevard beacon lights (slots 12..19)
        for bi in range(8):
            var lo = (12 + bi) * 16
            var pulse = Float32(0.85) + Float32(0.20) * sin(self.time * 2.1 + Float32(bi) * 0.9)
            self.lights[lo] = Float32(-58.0) if (bi % 2) == 0 else Float32(58.0)
            self.lights[lo + 1] = 24.0
            self.lights[lo + 2] = Float32(240.0) - Float32(bi) * 95.0
            self.lights[lo + 3] = 175.0
            self.lights[lo + 4] = 0.12; self.lights[lo + 5] = 0.88; self.lights[lo + 6] = 1.0
            self.lights[lo + 7] = 4.5 * pulse
            self.lights[lo + 8] = 0.0; self.lights[lo + 9] = -1.0; self.lights[lo + 10] = 0.0; self.lights[lo + 11] = 0.0

        # 4. Pack active explosion shockwave rings
        var ec = 0
        for ei in range(MAX_EXPLOSIONS):
            var ex = self.explosions[ei]
            if ex.active == 0:
                continue
            var t = ex.age / max(Float32(0.01), ex.max_age)
            var rad = Float32(3.0) + t * 44.0
            var fade = max(Float32(0.02), Float32(1.0) - t)
            var mo = ec * 16
            self.shock_mats[mo] = rad; self.shock_mats[mo + 1] = 0.0; self.shock_mats[mo + 2] = 0.0; self.shock_mats[mo + 3] = 0.0
            self.shock_mats[mo + 4] = 0.0; self.shock_mats[mo + 5] = rad; self.shock_mats[mo + 6] = 0.0; self.shock_mats[mo + 7] = 0.0
            self.shock_mats[mo + 8] = 0.0; self.shock_mats[mo + 9] = 0.0; self.shock_mats[mo + 10] = rad; self.shock_mats[mo + 11] = 0.0
            self.shock_mats[mo + 12] = ex.x; self.shock_mats[mo + 13] = ex.y; self.shock_mats[mo + 14] = ex.z; self.shock_mats[mo + 15] = 1.0
            var io = ec * 4
            self.shock_info[io] = ex.r; self.shock_info[io + 1] = ex.g; self.shock_info[io + 2] = ex.b; self.shock_info[io + 3] = fade
            ec += 1
        self.explosion_count = Int32(ec)


@always_inline
def _write_mat12(
    mut dst: Array[Float32, PILOT_COUNT * 16], slot: Int,
    px: Float32, py: Float32, pz: Float32, b: JetBasis, sx: Float32, sy: Float32, sz: Float32,
):
    var o = slot * 16
    dst[o] = b.right.x * sx;   dst[o + 1] = b.right.y * sx;   dst[o + 2] = b.right.z * sx;   dst[o + 3] = 0.0
    dst[o + 4] = b.up.x * sy;  dst[o + 5] = b.up.y * sy;      dst[o + 6] = b.up.z * sy;      dst[o + 7] = 0.0
    dst[o + 8] = b.forward.x * sz; dst[o + 9] = b.forward.y * sz; dst[o + 10] = b.forward.z * sz; dst[o + 11] = 0.0
    dst[o + 12] = px;          dst[o + 13] = py;              dst[o + 14] = pz;              dst[o + 15] = 1.0


# ============================================================================
# C-ABI WASM32 Exports (Zero-Copy Linear Memory Interface to Flint WebGPU)
# ============================================================================

@export("flint_nw_state_size")
def flint_nw_state_size() abi("C") -> Int32:
    return Int32(size_of[NeonWakeWasmState]())


@export("flint_nw_init")
def flint_nw_init(state_ptr: Int, seed: UInt32, demo_mode: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st.init(seed, demo_mode)
    return st.building_count


@export("flint_nw_build_mesh")
def flint_nw_build_mesh(state_ptr: Int, mesh_id: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.build_static_mesh(mesh_id)


@export("flint_nw_static_idx_count")
def flint_nw_static_idx_count(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, AnyOrigin[mut=False]](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.static_idx_count


@export("flint_nw_static_pos_ptr")
def flint_nw_static_pos_ptr(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_pos.unsafe_ptr()))


@export("flint_nw_static_norm_ptr")
def flint_nw_static_norm_ptr(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_norm.unsafe_ptr()))


@export("flint_nw_static_uv_ptr")
def flint_nw_static_uv_ptr(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_uv.unsafe_ptr()))


@export("flint_nw_static_idx_ptr")
def flint_nw_static_idx_ptr(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.static_idx.unsafe_ptr()))


@export("flint_nw_step")
def flint_nw_step(
    state_ptr: Int, dt: Float32, yaw_in: Float32, pitch_in: Float32, flags: Int32, aspect: Float32
) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(0)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st._step_sim(dt, yaw_in, pitch_in, flags, False)
    st._pack_frame_outputs(dt, aspect)
    return st.last_event_type | (st.last_event_victim << 8)


@export("flint_nw_set_mode")
def flint_nw_set_mode(state_ptr: Int, demo_autopilot: Int32, camera_mode: Int32) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    if demo_autopilot >= 0:
        st.demo_autopilot = demo_autopilot
    if camera_mode >= 0:
        st.camera_mode = camera_mode % 3
    return st.camera_mode


@export("flint_nw_respawn_local")
def flint_nw_respawn_local(state_ptr: Int) abi("C") -> Int32:
    if state_ptr == 0:
        return Int32(-1)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    st._respawn_pilot(0)
    return Int32(0)


@export("flint_nw_set_remote_pilot")
def flint_nw_set_remote_pilot(
    state_ptr: Int, slot: Int32, active: Int32,
    x: Float32, y: Float32, z: Float32,
    yaw: Float32, pitch: Float32, roll: Float32, speed: Float32, net_flags: Int32,
) abi("C") -> Int32:
    if state_ptr == 0 or slot < 1 or slot >= Int32(PILOT_COUNT):
        return Int32(-1)
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    var s = Int(slot)
    st.pilots[s].is_remote = active
    if active != 0:
        st.pilots[s].net_x = x; st.pilots[s].net_y = y; st.pilots[s].net_z = z
        st.pilots[s].net_yaw = yaw; st.pilots[s].net_pitch = pitch; st.pilots[s].net_roll = roll
        st.pilots[s].net_speed = speed; st.pilots[s].net_flags = net_flags
    return Int32(0)


@export("flint_nw_ribbon_pos_ptr")
def flint_nw_ribbon_pos_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_pos.unsafe_ptr()))


@export("flint_nw_ribbon_norm_ptr")
def flint_nw_ribbon_norm_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_norm.unsafe_ptr()))


@export("flint_nw_ribbon_uv_ptr")
def flint_nw_ribbon_uv_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_uv.unsafe_ptr()))


@export("flint_nw_ribbon_col_ptr")
def flint_nw_ribbon_col_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_col.unsafe_ptr()))


@export("flint_nw_ribbon_idx_ptr")
def flint_nw_ribbon_idx_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_idx.unsafe_ptr()))


@export("flint_nw_ribbon_active_ptr")
def flint_nw_ribbon_active_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.ribbon_active.unsafe_ptr()))


@export("flint_nw_jet_mats_ptr")
def flint_nw_jet_mats_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.jet_mats.unsafe_ptr()))


@export("flint_nw_thrust_mats_ptr")
def flint_nw_thrust_mats_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.thrust_mats.unsafe_ptr()))


@export("flint_nw_shock_mats_ptr")
def flint_nw_shock_mats_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.shock_mats.unsafe_ptr()))


@export("flint_nw_shock_info_ptr")
def flint_nw_shock_info_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.shock_info.unsafe_ptr()))


@export("flint_nw_shock_count")
def flint_nw_shock_count(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, AnyOrigin[mut=False]](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.explosion_count


@export("flint_nw_lights_ptr")
def flint_nw_lights_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.lights.unsafe_ptr()))


@export("flint_nw_camera_ptr")
def flint_nw_camera_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.camera_buf.unsafe_ptr()))


@export("flint_nw_pilot_hud_ptr")
def flint_nw_pilot_hud_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.pilot_hud.unsafe_ptr()))


@export("flint_nw_radar_buildings_ptr")
def flint_nw_radar_buildings_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.radar_buildings.unsafe_ptr()))


@export("flint_nw_radar_trails_ptr")
def flint_nw_radar_trails_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.radar_trails.unsafe_ptr()))


@export("flint_nw_radar_trail_counts_ptr")
def flint_nw_radar_trail_counts_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.radar_trail_counts.unsafe_ptr()))


@export("flint_nw_kill_feed_ptr")
def flint_nw_kill_feed_ptr(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, MutAnyOrigin](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return Int32(Int(st.kill_feed.unsafe_ptr()))


@export("flint_nw_kill_feed_count")
def flint_nw_kill_feed_count(state_ptr: Int) abi("C") -> Int32:
    ref st = Pointer[NeonWakeWasmState, AnyOrigin[mut=False]](unsafe_from_address=state_ptr)[unsafe_offset=0]
    return st.kill_feed_count
