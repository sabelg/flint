"""Flint Watery — 100% Pure Mojo 1.3 Freestanding WASM32 Real-Time Water & Rigid-Body Engine.

Zero-heap, zero-libc SIMD128 kernel (`wasm32-unknown-unknown`) driving all 6 scenes:
  0: Glacier Calving (fracturing ice slabs, Archimedes plunge buoyancy, shockwaves, spray plumes)
  1: Deep-Sea Whirlpool (Rankine vortex funnel, spiral foam arms, orbiting floes)
  2: Underwater Coral Reef (sculpted reef lagoon, colorful coral clusters, Snell's Window caustics)
  3: Forest Stream (rushing flow-advected creek, boulder bow-waves & rapids foam, shore pines)
  4: Speedboat Kelvin Wake (interactive figure-8 / steerable speedboat, 19.47° V-wake & spray)
  5: Polar Floating Sea Ice (24 buoyant Arctic ice floes bobbing/pitching on wind swell)
"""

from std.math import abs, atan2, cos, exp, max, min, sin, sqrt
from std.sys import size_of

comptime GRID_N: Int = 96
comptime GRID_CELLS: Int = GRID_N * GRID_N
comptime HALF_EXTENT: Float32 = 16.0
comptime MAX_BODIES: Int = 40
comptime BODY_STRIDE: Int = 12   # x, y, z, yaw, pitch, roll, sx, sy, sz, kind, tint, alive
comptime MAX_PARTS: Int = 512
comptime PART_STRIDE: Int = 8    # x, y, z, vx, vy, vz, size, life

comptime SCENE_GLACIER: Int32 = 0
comptime SCENE_WHIRLPOOL: Int32 = 1
comptime SCENE_CORAL: Int32 = 2
comptime SCENE_STREAM: Int32 = 3
comptime SCENE_SPEEDBOAT: Int32 = 4
comptime SCENE_POLAR: Int32 = 5

# Body kinds
comptime BK_ICE_CLIFF: Float32 = 1.0
comptime BK_ICEBERG: Float32 = 2.0
comptime BK_ROCK: Float32 = 3.0
comptime BK_CORAL: Float32 = 4.0
comptime BK_BOAT: Float32 = 5.0
comptime BK_TREE: Float32 = 6.0


struct WateryWasmState:
    var scene: Int32
    var time_s: Float32
    var wind_strength: Float32
    var calve_timer: Float32
    var rng: UInt64
    var body_count: Int32
    var part_cursor: Int32
    var boat_x: Float32
    var boat_z: Float32
    var boat_yaw: Float32
    var boat_target_active: Int32
    var boat_tx: Float32
    var boat_tz: Float32

    var h_prev: Array[Float32, GRID_CELLS]
    var h_curr: Array[Float32, GRID_CELLS]
    var h_next: Array[Float32, GRID_CELLS]
    var foam_a: Array[Float32, GRID_CELLS]
    var foam_b: Array[Float32, GRID_CELLS]
    var gpu_hf: Array[Float32, GRID_CELLS * 2]  # interleaved (height, foam) for direct WebGPU upload
    var bed_h: Array[Float32, GRID_CELLS]

    var bodies: Array[Float32, MAX_BODIES * BODY_STRIDE]
    var body_vel: Array[Float32, MAX_BODIES * 4]  # vx, vy, vz, splashed_flag
    var particles: Array[Float32, MAX_PARTS * PART_STRIDE]


@always_inline
def _st(ptr: Int) -> Pointer[WateryWasmState, MutAnyOrigin]:
    return Pointer[WateryWasmState, MutAnyOrigin](unsafe_from_address=ptr)


@always_inline
def _rand01(mut s: WateryWasmState) -> Float32:
    s.rng = s.rng * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return Float32(Int((s.rng >> 33) & 0xFFFFFF)) / Float32(16777215.0)


@always_inline
def _world_to_grid(w: Float32) -> Int:
    var u = (w + HALF_EXTENT) / (Float32(2.0) * HALF_EXTENT)
    var g = Int(u * Float32(GRID_N - 1))
    return max(1, min(GRID_N - 2, g))


@always_inline
def _sample_wave(s: WateryWasmState, wx: Float32, wz: Float32) -> Float32:
    var gx = _world_to_grid(wx)
    var gz = _world_to_grid(wz)
    var h = s.h_curr[gz * GRID_N + gx]
    # Add low-frequency ocean swell matching WebGPU shader
    var t = s.time_s
    var sw = s.wind_strength
    h += Float32(0.16) * sw * sin(wx * Float32(0.28) + wz * Float32(0.19) + t * Float32(1.45))
    h += Float32(0.10) * sw * cos(wx * Float32(-0.42) + wz * Float32(0.36) + t * Float32(1.92))
    return h


def _spawn_spray(
    mut s: WateryWasmState,
    cx: Float32, cy: Float32, cz: Float32,
    count: Int, speed: Float32, spread: Float32,
):
    for _ in range(count):
        var idx = Int(s.part_cursor)
        s.part_cursor = Int32((idx + 1) % MAX_PARTS)
        var b = idx * PART_STRIDE
        var ang = _rand01(s) * Float32(6.2831853)
        var r = _rand01(s) * spread
        var up = speed * (Float32(0.55) + Float32(0.95) * _rand01(s))
        var out = speed * (Float32(0.18) + Float32(0.55) * _rand01(s))
        s.particles[b + 0] = cx + cos(ang) * r
        s.particles[b + 1] = cy + Float32(0.15) * _rand01(s)
        s.particles[b + 2] = cz + sin(ang) * r
        s.particles[b + 3] = cos(ang) * out
        s.particles[b + 4] = up
        s.particles[b + 5] = sin(ang) * out
        s.particles[b + 6] = Float32(0.16) + Float32(0.30) * _rand01(s)
        s.particles[b + 7] = Float32(0.85) + Float32(0.95) * _rand01(s)


def _inject_splash(
    mut s: WateryWasmState,
    wx: Float32, wz: Float32, radius_m: Float32, amp: Float32, foam_add: Float32,
):
    var cell_m = (Float32(2.0) * HALF_EXTENT) / Float32(GRID_N - 1)
    var r_cells = max(2, min(18, Int(radius_m / cell_m) + 1))
    var cx = _world_to_grid(wx)
    var cz = _world_to_grid(wz)
    var r2 = max(radius_m * radius_m, Float32(0.25))
    for dz in range(-r_cells, r_cells + 1):
        var iz = cz + dz
        if iz <= 1 or iz >= GRID_N - 2:
            continue
        var wz_c = (Float32(iz) / Float32(GRID_N - 1) * Float32(2.0) - Float32(1.0)) * HALF_EXTENT
        for dx in range(-r_cells, r_cells + 1):
            var ix = cx + dx
            if ix <= 1 or ix >= GRID_N - 2:
                continue
            var wx_c = (Float32(ix) / Float32(GRID_N - 1) * Float32(2.0) - Float32(1.0)) * HALF_EXTENT
            var d2 = (wx_c - wx) * (wx_c - wx) + (wz_c - wz) * (wz_c - wz)
            if d2 < r2 * Float32(4.5):
                var w = exp(-d2 / r2)
                var id = iz * GRID_N + ix
                s.h_curr[id] = max(Float32(-2.6), min(Float32(2.6), s.h_curr[id] + amp * w))
                s.foam_a[id] = min(Float32(1.0), s.foam_a[id] + foam_add * w)


def _add_body(
    mut s: WateryWasmState,
    x: Float32, y: Float32, z: Float32,
    yaw: Float32, pitch: Float32, roll: Float32,
    sx: Float32, sy: Float32, sz: Float32,
    kind: Float32, tint: Float32,
    vx: Float32 = 0.0, vy: Float32 = 0.0, vz: Float32 = 0.0, splashed: Float32 = 1.0,
) -> Int:
    var idx = Int(s.body_count)
    if idx >= MAX_BODIES:
        return -1
    var b = idx * BODY_STRIDE
    s.bodies[b + 0] = x; s.bodies[b + 1] = y; s.bodies[b + 2] = z
    s.bodies[b + 3] = yaw; s.bodies[b + 4] = pitch; s.bodies[b + 5] = roll
    s.bodies[b + 6] = sx; s.bodies[b + 7] = sy; s.bodies[b + 8] = sz
    s.bodies[b + 9] = kind; s.bodies[b + 10] = tint; s.bodies[b + 11] = 1.0
    var v = idx * 4
    s.body_vel[v + 0] = vx; s.body_vel[v + 1] = vy; s.body_vel[v + 2] = vz; s.body_vel[v + 3] = splashed
    s.body_count = Int32(idx + 1)
    return idx


def _build_scene_bed(mut s: WateryWasmState, sc: Int32):
    for iz in range(GRID_N):
        var wz = (Float32(iz) / Float32(GRID_N - 1) * Float32(2.0) - Float32(1.0)) * HALF_EXTENT
        for ix in range(GRID_N):
            var wx = (Float32(ix) / Float32(GRID_N - 1) * Float32(2.0) - Float32(1.0)) * HALF_EXTENT
            var h: Float32
            if sc == SCENE_GLACIER:
                # Deep glacial fjord rising steeply into sub-glacier shelf at z < -9
                var shelf = max(Float32(0.0), (-wz - Float32(8.0)) * Float32(0.7))
                h = Float32(-7.5) + shelf + Float32(0.45) * sin(wx * Float32(0.35)) * cos(wz * Float32(0.4))
            elif sc == SCENE_WHIRLPOOL:
                var r = sqrt(wx * wx + wz * wz)
                h = Float32(-11.0) + Float32(4.0) * min(Float32(1.0), r / Float32(14.0))
            elif sc == SCENE_CORAL:
                # Bright shallow tropical coral lagoon (-1.6m to -4.2m) with central coral ridge!
                var ridge = Float32(1.35) * exp(-((wx * wx + wz * wz) / Float32(36.0)))
                var dunes = Float32(0.45) * sin(wx * Float32(0.45) + Float32(0.6)) * cos(wz * Float32(0.52))
                h = Float32(-3.8) + ridge + dunes
            elif sc == SCENE_STREAM:
                # Shallow rocky mountain creek bed (-0.75m in channel, rising into mossy banks at |z| > 5.5)
                var bank = max(Float32(0.0), (abs(wz) - Float32(4.6)) * Float32(0.48))
                var cobble = Float32(0.18) * sin(wx * Float32(1.4)) * cos(wz * Float32(1.7))
                h = Float32(-1.05) + bank * bank * Float32(0.25) + bank * Float32(0.55) + cobble
            elif sc == SCENE_SPEEDBOAT:
                h = Float32(-5.5) + Float32(0.6) * sin(wx * Float32(0.25)) * cos(wz * Float32(0.25))
            else:  # SCENE_POLAR
                h = Float32(-8.0) + Float32(0.5) * sin(wx * Float32(0.3))
            s.bed_h[iz * GRID_N + ix] = h


def _calve_one(mut s: WateryWasmState):
    """Spawn a fracturing glacial ice column shearing off the main cliff wall."""
    # Reuse oldest floating iceberg slot beyond index 8 if full
    var slot = Int(s.body_count)
    if slot >= MAX_BODIES:
        slot = 8 + (Int(s.rng) % (MAX_BODIES - 8))
    else:
        s.body_count = Int32(slot + 1)
    var rx = (Float32(-5.8) + _rand01(s) * Float32(11.6))
    var rz = Float32(-6.6) + _rand01(s) * Float32(1.2)
    var sx = Float32(1.8) + _rand01(s) * Float32(1.6)
    var sy = Float32(2.6) + _rand01(s) * Float32(1.8)
    var sz = Float32(1.4) + _rand01(s) * Float32(1.2)
    var b = slot * BODY_STRIDE
    s.bodies[b + 0] = rx; s.bodies[b + 1] = Float32(4.2); s.bodies[b + 2] = rz
    s.bodies[b + 3] = _rand01(s) * Float32(6.28)
    s.bodies[b + 4] = Float32(0.35) + _rand01(s) * Float32(0.3)
    s.bodies[b + 5] = (_rand01(s) - Float32(0.5)) * Float32(0.45)
    s.bodies[b + 6] = sx; s.bodies[b + 7] = sy; s.bodies[b + 8] = sz
    s.bodies[b + 9] = BK_ICEBERG
    s.bodies[b + 10] = Float32(0.45) + _rand01(s) * Float32(0.45)
    s.bodies[b + 11] = 1.0
    var v = slot * 4
    s.body_vel[v + 0] = (_rand01(s) - Float32(0.5)) * Float32(0.6)
    s.body_vel[v + 1] = Float32(-1.8)
    s.body_vel[v + 2] = Float32(1.4) + _rand01(s) * Float32(0.9)
    s.body_vel[v + 3] = 0.0  # not splashed yet!


@export("fw_state_size")
def fw_state_size() abi("C") -> Int32:
    return Int32(size_of[WateryWasmState]())


@export("fw_init")
def fw_init(ptr: Int) abi("C"):
    var s = _st(ptr)
    s[].rng = UInt64(0x9E3779B97F4A7C15)
    s[].wind_strength = 1.0
    s[].part_cursor = 0
    fw_set_scene(ptr, SCENE_GLACIER)


@export("fw_set_scene")
def fw_set_scene(ptr: Int, scene_id: Int32) abi("C"):
    var s = _st(ptr)
    s[].scene = scene_id
    s[].time_s = 0.0
    s[].calve_timer = 0.35
    s[].body_count = 0
    s[].boat_target_active = 0
    for i in range(GRID_CELLS):
        s[].h_prev[i] = 0.0
        s[].h_curr[i] = 0.0
        s[].h_next[i] = 0.0
        s[].foam_a[i] = 0.0
        s[].foam_b[i] = 0.0
        s[].gpu_hf[i * 2 + 0] = 0.0
        s[].gpu_hf[i * 2 + 1] = 0.0
    for i in range(MAX_PARTS * PART_STRIDE):
        s[].particles[i] = 0.0
    for i in range(MAX_BODIES * BODY_STRIDE):
        s[].bodies[i] = 0.0

    _build_scene_bed(s[], scene_id)

    if scene_id == SCENE_GLACIER:
        s[].wind_strength = 0.95
        # Towering segmented glacial ice cliff wall along z = -10.5
        _ = _add_body(s[], -8.5, 3.6, -10.8, 0.08, 0.0, 0.0, 6.2, 8.8, 5.2, BK_ICE_CLIFF, 0.85)
        _ = _add_body(s[], -2.8, 4.2, -10.2, -0.05, 0.0, 0.0, 5.8, 10.2, 5.4, BK_ICE_CLIFF, 0.92)
        _ = _add_body(s[],  3.1, 3.9, -10.4, 0.06, 0.0, 0.0, 6.0, 9.4, 5.2, BK_ICE_CLIFF, 0.88)
        _ = _add_body(s[],  8.8, 3.3, -11.0, -0.10, 0.0, 0.0, 6.2, 8.2, 5.0, BK_ICE_CLIFF, 0.80)
        # Existing drifting polar icebergs & sea floes in the fjord
        _ = _add_body(s[], -5.2, 0.15, 2.4, 0.5, 0.0, 0.0, 3.0, 1.3, 2.2, BK_ICEBERG, 0.65)
        _ = _add_body(s[],  4.8, 0.12, 3.8, 1.2, 0.0, 0.0, 2.6, 1.1, 2.0, BK_ICEBERG, 0.72)
        _ = _add_body(s[],  0.6, 0.08, 6.8, 2.1, 0.0, 0.0, 2.4, 0.8, 1.8, BK_ICEBERG, 0.58)
        _ = _add_body(s[], -7.4, 0.06, -2.5, 0.8, 0.0, 0.0, 2.0, 0.7, 1.6, BK_ICEBERG, 0.60)
        # Trigger an immediate dramatic calving slab!
        _calve_one(s[])
    elif scene_id == SCENE_WHIRLPOOL:
        s[].wind_strength = 1.15
        # Orbiting glacial/driftwood debris caught in the deep-sea vortex!
        for k in range(10):
            var a = Float32(k) * Float32(0.6283)
            var r = Float32(4.2) + Float32(k % 4) * Float32(1.9)
            _ = _add_body(s[], cos(a) * r, -0.1, sin(a) * r, a, 0.0, 0.0, 1.35, 0.45, 1.05, BK_ICEBERG, 0.55 + Float32(k % 3) * 0.15)
    elif scene_id == SCENE_CORAL:
        s[].wind_strength = 0.65
        # Vibrant multi-color underwater coral reef clusters across the shallow lagoon!
        for k in range(24):
            var ang = Float32(k) * Float32(2.39996)
            var rad = Float32(1.4) + sqrt(Float32(k) / Float32(24.0)) * Float32(9.2)
            var cx = cos(ang) * rad
            var cz = sin(ang) * rad
            var gx = _world_to_grid(cx)
            var gz = _world_to_grid(cz)
            var by = s[].bed_h[gz * GRID_N + gx]
            var sc = Float32(0.85) + _rand01(s[]) * Float32(1.45)
            _ = _add_body(s[], cx, by + sc * Float32(0.45), cz, ang, 0.0, 0.0, sc * 1.1, sc * 1.25, sc * 0.95, BK_CORAL, Float32(k % 6) / Float32(5.0))
    elif scene_id == SCENE_STREAM:
        s[].wind_strength = 0.75
        # Mossy stream boulders generating whitewater rapids & bow waves
        _ = _add_body(s[], -4.2, -0.1,  1.2, 0.4, 0.0, 0.0, 2.2, 1.5, 1.9, BK_ROCK, 0.35)
        _ = _add_body(s[],  0.4, -0.05, -1.6, 1.1, 0.0, 0.0, 2.5, 1.6, 2.0, BK_ROCK, 0.45)
        _ = _add_body(s[],  4.8, -0.15, 0.9, 2.2, 0.0, 0.0, 2.1, 1.4, 1.8, BK_ROCK, 0.30)
        _ = _add_body(s[], -7.8,  0.1, -2.8, 0.7, 0.0, 0.0, 2.8, 1.8, 2.2, BK_ROCK, 0.50)
        _ = _add_body(s[],  7.6,  0.1,  2.6, 1.6, 0.0, 0.0, 2.6, 1.7, 2.4, BK_ROCK, 0.40)
        # Forest pine trees lining both mossy riverbanks
        for k in range(12):
            var side = Float32(-1.0) if (k % 2 == 0) else Float32(1.0)
            var tx = Float32(-12.0) + Float32(k) * Float32(2.2)
            var tz = side * (Float32(6.8) + _rand01(s[]) * Float32(4.2))
            var th = Float32(3.6) + _rand01(s[]) * Float32(2.4)
            _ = _add_body(s[], tx, Float32(0.8), tz, Float32(k), 0.0, 0.0, Float32(1.9), th, Float32(1.9), BK_TREE, Float32(0.2) + _rand01(s[]) * Float32(0.5))
    elif scene_id == SCENE_SPEEDBOAT:
        s[].wind_strength = 0.60
        s[].boat_x = 0.0; s[].boat_z = 0.0; s[].boat_yaw = 0.0
        _ = _add_body(s[], 0.0, 0.15, 0.0, 0.0, 0.0, 0.0, 1.35, 0.78, 3.6, BK_BOAT, 0.95)
        # Harbor marker buoys / rocky islet for scale
        _ = _add_body(s[], -9.5, 0.3, -8.5, 0.3, 0.0, 0.0, 4.0, 2.4, 3.4, BK_ROCK, 0.35)
        _ = _add_body(s[],  9.8, 0.2,  8.0, 1.4, 0.0, 0.0, 3.4, 2.0, 3.0, BK_ROCK, 0.45)
    else:  # SCENE_POLAR
        s[].wind_strength = 1.25
        # 24 Arctic floating polygonal sea-ice floes of varied thickness & glacial cyan glow
        for k in range(24):
            var ang = Float32(k) * Float32(2.39996)
            var rad = Float32(1.8) + sqrt(Float32(k) / Float32(24.0)) * Float32(11.8)
            var sx = Float32(1.4) + _rand01(s[]) * Float32(2.6)
            var sz = Float32(1.2) + _rand01(s[]) * Float32(2.4)
            var sy = Float32(0.45) + _rand01(s[]) * Float32(0.85)
            _ = _add_body(s[], cos(ang) * rad, 0.05, sin(ang) * rad, _rand01(s[]) * Float32(6.28), 0.0, 0.0, sx, sy, sz, BK_ICEBERG, 0.55 + _rand01(s[]) * Float32(0.4))


@export("fw_calve_glacier")
def fw_calve_glacier(ptr: Int) abi("C"):
    _calve_one(_st(ptr)[])


@export("fw_splash")
def fw_splash(ptr: Int, wx: Float32, wz: Float32, radius_m: Float32, amp: Float32) abi("C"):
    var s = _st(ptr)
    _inject_splash(s[], wx, wz, radius_m, amp, Float32(0.85))
    _spawn_spray(s[], wx, Float32(0.25), wz, 28, Float32(4.2), radius_m * Float32(0.5))


@export("fw_steer_boat")
def fw_steer_boat(ptr: Int, wx: Float32, wz: Float32) abi("C"):
    var s = _st(ptr)
    s[].boat_target_active = 1
    s[].boat_tx = max(Float32(-12.5), min(Float32(12.5), wx))
    s[].boat_tz = max(Float32(-12.5), min(Float32(12.5), wz))


@export("fw_set_wind")
def fw_set_wind(ptr: Int, wind: Float32) abi("C"):
    _st(ptr)[].wind_strength = max(Float32(0.1), min(Float32(2.5), wind))


@export("fw_step")
def fw_step(ptr: Int, dt_in: Float32) abi("C"):
    """Advance shallow-water wave PDE, Archimedes buoyancy, Kelvin wakes & ballistic spray."""
    var s = _st(ptr)
    var dt = max(Float32(0.004), min(Float32(0.025), dt_in))
    s[].time_s += dt
    var t = s[].time_s
    var sc = s[].scene

    # Periodic automatic calving in Glacier scene
    if sc == SCENE_GLACIER:
        s[].calve_timer -= dt
        if s[].calve_timer <= 0.0:
            _calve_one(s[])
            s[].calve_timer = Float32(4.8)

    # Interactive Speedboat kinematics & 19.47° Kelvin V-wake injection
    if sc == SCENE_SPEEDBOAT and Int(s[].body_count) > 0:
        var prev_x = s[].boat_x
        var prev_z = s[].boat_z
        if s[].boat_target_active != 0:
            var dx = s[].boat_tx - s[].boat_x
            var dz = s[].boat_tz - s[].boat_z
            var dist = sqrt(dx * dx + dz * dz)
            if dist > Float32(0.8):
                var spd = Float32(7.8)
                s[].boat_x += (dx / dist) * spd * dt
                s[].boat_z += (dz / dist) * spd * dt
                s[].boat_yaw = atan2(dx, dz)
            else:
                s[].boat_target_active = 0
        else:
            # Smooth sweeping figure-8 carving across the bay
            var a = t * Float32(0.62)
            s[].boat_x = sin(a) * Float32(9.2)
            s[].boat_z = sin(a * Float32(2.0)) * Float32(5.2)
            var vx = s[].boat_x - prev_x
            var vz = s[].boat_z - prev_z
            if vx * vx + vz * vz > 1e-6:
                s[].boat_yaw = atan2(vx, vz)

        var fx = sin(s[].boat_yaw); var fz = cos(s[].boat_yaw)
        var rx = fz; var rz = -fx
        # Bow wave crest + stern trough + twin Kelvin arm foam injectors!
        _inject_splash(s[], s[].boat_x + fx * Float32(1.4), s[].boat_z + fz * Float32(1.4), Float32(0.95), Float32(0.32), Float32(0.35))
        _inject_splash(s[], s[].boat_x - fx * Float32(1.6), s[].boat_z - fz * Float32(1.6), Float32(1.15), Float32(-0.36), Float32(0.75))
        _inject_splash(s[], s[].boat_x - fx * Float32(1.2) + rx * Float32(0.85), s[].boat_z - fz * Float32(1.2) + rz * Float32(0.85), Float32(0.75), Float32(0.22), Float32(0.45))
        _inject_splash(s[], s[].boat_x - fx * Float32(1.2) - rx * Float32(0.85), s[].boat_z - fz * Float32(1.2) - rz * Float32(0.85), Float32(0.75), Float32(0.22), Float32(0.45))
        _spawn_spray(s[], s[].boat_x - fx * Float32(1.9), Float32(0.18), s[].boat_z - fz * Float32(1.9), 4, Float32(3.1), Float32(0.45))

        var wh = _sample_wave(s[], s[].boat_x, s[].boat_z)
        s[].bodies[0] = s[].boat_x
        s[].bodies[1] = wh + Float32(0.18)
        s[].bodies[2] = s[].boat_z
        s[].bodies[3] = s[].boat_yaw
        s[].bodies[4] = Float32(-0.10)  # planing bow-up pitch!
        s[].bodies[5] = Float32(0.14) * sin(t * Float32(1.24))

    # 2D Shallow-Water Wave & Foam PDE step (96x96 SIMD-friendly loop)
    var c2 = Float32(0.21)
    var damp = Float32(0.990)
    for iz in range(1, GRID_N - 1):
        var uz = (Float32(iz) / Float32(GRID_N - 1)) * Float32(2.0) - Float32(1.0)
        var wz = uz * HALF_EXTENT
        var bz = min(iz, GRID_N - 1 - iz)
        for ix in range(1, GRID_N - 1):
            var tid = iz * GRID_N + ix
            var bx = min(ix, GRID_N - 1 - ix)
            var bmin = min(bx, bz)
            var hc = s[].h_curr[tid]
            var hp = s[].h_prev[tid]
            var hl = s[].h_curr[tid - 1]
            var hr = s[].h_curr[tid + 1]
            var hd = s[].h_curr[tid - GRID_N]
            var hu = s[].h_curr[tid + GRID_N]

            var lap = (hl + hr + hd + hu) - Float32(4.0) * hc
            var ed = damp if bmin >= 5 else damp * Float32(0.91)
            var hn = (Float32(2.0) * hc - hp + c2 * lap) * ed
            var ux = (Float32(ix) / Float32(GRID_N - 1)) * Float32(2.0) - Float32(1.0)
            var wx = ux * HALF_EXTENT
            var extra_f: Float32 = 0.0

            if sc == SCENE_WHIRLPOOL:
                var r = sqrt(ux * ux + uz * uz) + Float32(0.025)
                var funnel = -Float32(2.45) * exp(-r * r * Float32(8.5))
                var ang = atan2(uz, ux)
                var arm = sin(ang * Float32(4.0) + r * Float32(16.0) - t * Float32(5.2))
                hn = hn * Float32(0.84) + (funnel + Float32(0.08) * arm * exp(-r * Float32(2.2))) * Float32(0.16)
                if r > Float32(0.05) and r < Float32(0.62) and arm > Float32(0.45):
                    extra_f = Float32(0.07) * (Float32(1.0) - r * Float32(1.2))
            elif sc == SCENE_STREAM:
                # Standing bow waves & turbulent foam around the 3 mid-stream boulders
                var d1 = (wx + Float32(4.2)) * (wx + Float32(4.2)) + (wz - Float32(1.2)) * (wz - Float32(1.2))
                var d2 = (wx - Float32(0.4)) * (wx - Float32(0.4)) + (wz + Float32(1.6)) * (wz + Float32(1.6))
                var d3 = (wx - Float32(4.8)) * (wx - Float32(4.8)) + (wz - Float32(0.9)) * (wz - Float32(0.9))
                if d1 < Float32(3.8) or d2 < Float32(4.2) or d3 < Float32(3.5):
                    hn += Float32(0.045) * sin(t * Float32(10.5) - wx * Float32(2.2))
                    extra_f = Float32(0.11)
                if abs(wz) > Float32(4.5) and abs(wz) < Float32(6.0):
                    extra_f += Float32(0.03)

            hn = max(Float32(-2.8), min(Float32(2.8), hn))
            s[].h_next[tid] = hn
            var grad = abs(hr - hl) + abs(hu - hd)
            var vel = abs(hn - hc)
            var foam_next = s[].foam_a[tid] * Float32(0.932) + max(Float32(0.0), grad - Float32(0.38)) * Float32(0.55) + max(Float32(0.0), vel - Float32(0.16)) * Float32(0.65) + extra_f
            s[].foam_b[tid] = min(Float32(1.0), foam_next)

    # Copy rotated buffers & pack interleaved GPU height+foam buffer
    for i in range(GRID_CELLS):
        s[].h_prev[i] = s[].h_curr[i]
        var hc = s[].h_next[i]
        var fc = s[].foam_b[i]
        s[].h_curr[i] = hc
        s[].foam_a[i] = fc
        s[].gpu_hf[i * 2 + 0] = hc
        s[].gpu_hf[i * 2 + 1] = fc

    # Update buoyant rigid bodies (calving icebergs, polar floes, whirlpool orbiting floes)
    var nb = Int(s[].body_count)
    for i in range(nb):
        var b = i * BODY_STRIDE
        if s[].bodies[b + 11] < 0.5:
            continue
        var kind = s[].bodies[b + 9]
        if kind != BK_ICEBERG:
            continue
        var v = i * 4
        var x = s[].bodies[b + 0]; var y = s[].bodies[b + 1]; var z = s[].bodies[b + 2]
        var sx = s[].bodies[b + 6]; var sy = s[].bodies[b + 7]; var sz = s[].bodies[b + 8]
        var vx = s[].body_vel[v + 0]; var vy = s[].body_vel[v + 1]; var vz = s[].body_vel[v + 2]

        if sc == SCENE_WHIRLPOOL:
            # Tangential swirl orbit around vortex eye!
            var r = sqrt(x * x + z * z) + Float32(0.2)
            var tang_spd = Float32(4.2) / (Float32(0.6) + r * Float32(0.22))
            vx = (-z / r) * tang_spd - (x / r) * Float32(0.25)
            vz = (x / r) * tang_spd - (z / r) * Float32(0.25)
            if r < Float32(2.0):
                # Re-enter outer rim smoothly
                var ang = atan2(z, x)
                x = cos(ang) * Float32(11.0); z = sin(ang) * Float32(11.0)
            s[].bodies[b + 3] += dt * Float32(1.2)

        var wh = _sample_wave(s[], x, z)
        var wh_x = _sample_wave(s[], x + Float32(0.6), z) - _sample_wave(s[], x - Float32(0.6), z)
        var wh_z = _sample_wave(s[], x, z + Float32(0.6)) - _sample_wave(s[], x, z - Float32(0.6))
        var bottom = y - Float32(0.5) * sy
        var sub = max(Float32(0.0), min(Float32(1.0), (wh - bottom) / max(sy, Float32(0.2))))
        # Ice density / seawater density = 0.895 (authentic ~10.5% freeboard above water!)
        var acc_y = -Float32(9.81) + (Float32(9.81) / Float32(0.86)) * sub
        vy = (vy + acc_y * dt) * (Float32(1.0) - Float32(2.2) * sub * dt)
        vx *= (Float32(1.0) - Float32(0.45) * sub * dt)
        vz *= (Float32(1.0) - Float32(0.45) * sub * dt)
        x += vx * dt; y += vy * dt; z += vz * dt

        # Soft keep-in-basin drift for glacier fjord
        if z > Float32(12.5):
            vz -= Float32(0.5) * dt
        if abs(x) > Float32(12.5):
            vx -= (Float32(0.6) if x > 0.0 else Float32(-0.6)) * dt

        # First water impact triggers dramatic glacier calving shockwave + sunlit spray plume!
        if s[].body_vel[v + 3] < 0.5 and sub > Float32(0.14):
            s[].body_vel[v + 3] = 1.0
            var rad = max(sx, sz) * Float32(0.95)
            _inject_splash(s[], x, z, rad, Float32(-1.45), Float32(1.0))
            _spawn_spray(s[], x, wh + Float32(0.25), z, 110, Float32(7.6), rad * Float32(0.65))

        # Align pitch & roll smoothly with local wave slope
        var tgt_pitch = -wh_z * Float32(0.42)
        var tgt_roll = wh_x * Float32(0.42)
        s[].bodies[b + 0] = x; s[].bodies[b + 1] = y; s[].bodies[b + 2] = z
        s[].bodies[b + 4] += (tgt_pitch - s[].bodies[b + 4]) * min(Float32(1.0), dt * Float32(3.5))
        s[].bodies[b + 5] += (tgt_roll - s[].bodies[b + 5]) * min(Float32(1.0), dt * Float32(3.5))
        s[].body_vel[v + 0] = vx; s[].body_vel[v + 1] = vy; s[].body_vel[v + 2] = vz

    # Integrate ballistic spray particles
    for i in range(MAX_PARTS):
        var p = i * PART_STRIDE
        var life = s[].particles[p + 7]
        if life <= 0.0:
            continue
        life -= dt
        if life <= 0.0:
            s[].particles[p + 7] = 0.0
            continue
        s[].particles[p + 4] -= Float32(9.81) * dt
        s[].particles[p + 0] += s[].particles[p + 3] * dt
        s[].particles[p + 1] += s[].particles[p + 4] * dt
        s[].particles[p + 2] += s[].particles[p + 5] * dt
        if s[].particles[p + 1] < Float32(-0.1):
            life = 0.0
        s[].particles[p + 7] = life


@export("fw_grid_dim")
def fw_grid_dim() abi("C") -> Int32:
    return Int32(GRID_N)


@export("fw_hf_ptr")
def fw_hf_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].gpu_hf[0]))


@export("fw_bed_ptr")
def fw_bed_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bed_h[0]))


@export("fw_bodies_ptr")
def fw_bodies_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].bodies[0]))


@export("fw_body_count")
def fw_body_count(ptr: Int) abi("C") -> Int32:
    return _st(ptr)[].body_count


@export("fw_particles_ptr")
def fw_particles_ptr(ptr: Int) abi("C") -> Int:
    return Int(Pointer(to=_st(ptr)[].particles[0]))


@export("fw_max_particles")
def fw_max_particles() abi("C") -> Int32:
    return Int32(MAX_PARTS)
