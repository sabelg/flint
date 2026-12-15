"""Freestanding Zero-Allocation Pure-Mojo WASM Arena-ECS + 6-DOF Physics World Runtime (`flint.wasm.world_runtime`).

Compiles cleanly both natively (`-I src -I tests -O3 --fp-mode contract=off --Werror`)
and to a freestanding `wasm32-unknown-unknown` binary via:
    `python3 tools/sketch_wasm.py --mode world-runtime <mojo> src/flint/wasm/world_runtime.mojo <out.wasm>`

Zero heap allocations, zero OS syscalls, deterministic IEEE-754 fixed-step simulation:
  - Generational SoA Arena-ECS (`WASM_MAX_ENTITIES = 256`, O(1) spawn/despawn/validate)
  - 6-DOF rigid-body dynamics: quaternion integration, world-rotated inverse inertia tensor
    `I_world^-1 = R * diag(inv_I) * R^T`, sphere/box/capsule narrowphase, ground plane,
    impulse + Coulomb friction + angular impulse `r x J`, Baumgarte positional correction,
    sleep islands, and distance/spring joints (`WASM_MAX_JOINTS = 64`).
  - 4-wheel raycast vehicle dynamics (`WASM_MAX_VEHICLES = 16`): per-wheel suspension
    spring/damper, Ackermann steering, throttle/brake, lateral tire slip friction, and
    pitch/roll chassis weight transfer.
  - Capsule character controller (`step_character`) driven by unified Gamepad, Multi-Touch,
    Virtual Dual-Stick, and Gyroscope quaternion input (`WasmInputState`).
  - Zero-copy linear-memory transform slab (`flint_world_sync_transforms_ptr`,
    `flint_world_sync_transform_count`) consumed directly by WebGPU / WebGL2 instancing.
"""
from std.ffi import external_call
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.sys import size_of
from std.memory import bitcast
from flint.wasm_abi.pcg_storage import compiled_pcg_layout_ptr
from flint.wasm_abi.pcg_storage import WasmPcgStorage

comptime WASM_MAX_ENTITIES: Int = 256
comptime WASM_MAX_VEHICLES: Int = 16
comptime WASM_MAX_JOINTS: Int = 64
comptime WASM_MAX_TOUCHES: Int = 4
comptime WASM_SPEECH_MAX_BYTES: Int = 256
comptime WASM_SLAB_FLOATS_PER_ENTITY: Int = 12
comptime WASM_BROADPHASE_BUCKETS: Int = 256
comptime WASM_BROADPHASE_MAX_NODES: Int = 1024
comptime WASM_BROADPHASE_CELL_SIZE: Float32 = 4.0
comptime WASM_NET_PACKET_MAGIC: UInt32 = 0x574E5431  # "WNT1" quantized pose sync packet
comptime WASM_NET_MAX_PACKET_BYTES: Int = 512

# Component bitmask flags
comptime WASM_COMP_TRANSFORM: UInt32 = 1 << 0
comptime WASM_COMP_RIGIDBODY: UInt32 = 1 << 1
comptime WASM_COMP_COLLIDER: UInt32 = 1 << 2
comptime WASM_COMP_VEHICLE: UInt32 = 1 << 3
comptime WASM_COMP_CHARACTER: UInt32 = 1 << 4
comptime WASM_COMP_RENDER: UInt32 = 1 << 5

# Collider shapes
comptime WASM_SHAPE_NONE: Int32 = 0
comptime WASM_SHAPE_SPHERE: Int32 = 1
comptime WASM_SHAPE_BOX: Int32 = 2
comptime WASM_SHAPE_CAPSULE: Int32 = 3

# Default physics constants
comptime WASM_FIXED_DT: Float32 = 1.0 / 60.0
comptime WASM_SLEEP_LIN_SQ: Float32 = 0.0025
comptime WASM_SLEEP_ANG_SQ: Float32 = 0.0025
comptime WASM_SLEEP_TIME_SEC: Float32 = 0.75


@always_inline
def _wf_clamp(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _wf_safe(v: Float32, fallback: Float32 = Float32(0.0)) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _fnv1a_u32(h: UInt64, v: UInt32) -> UInt64:
    var out = h ^ UInt64(v & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 8) & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 16) & 0xFF)
    out *= UInt64(1099511628211)
    out ^= UInt64((v >> 24) & 0xFF)
    out *= UInt64(1099511628211)
    return out


@always_inline
def _fnv1a_f32(h: UInt64, v: Float32) -> UInt64:
    # Canonicalize -0.0 to +0.0 for cross-target determinism
    var clean = Float32(0.0) if v == Float32(0.0) else v
    return _fnv1a_u32(h, bitcast[DType.uint32](clean))


@always_inline
def _quat_rotate(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    vx: Float32, vy: Float32, vz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Rotates vector `v` by unit quaternion `q = (qx, qy, qz, qw)`."""
    var tx = Float32(2.0) * (qy * vz - qz * vy)
    var ty = Float32(2.0) * (qz * vx - qx * vz)
    var tz = Float32(2.0) * (qx * vy - qy * vx)
    var ox = vx + qw * tx + (qy * tz - qz * ty)
    var oy = vy + qw * ty + (qz * tx - qx * tz)
    var oz = vz + qw * tz + (qx * ty - qy * tx)
    return (ox, oy, oz)


@always_inline
def _quat_rotate_inv(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    vx: Float32, vy: Float32, vz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Rotates vector `v` by conjugate (inverse) of unit quaternion `q`."""
    return _quat_rotate(-qx, -qy, -qz, qw, vx, vy, vz)


@always_inline
def _quat_normalize(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    var n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if not isfinite(n2) or n2 <= Float32(1e-12):
        return (Float32(0.0), Float32(0.0), Float32(0.0), Float32(1.0))
    var inv = Float32(1.0) / sqrt(n2)
    return (qx * inv, qy * inv, qz * inv, qw * inv)


@always_inline
def _apply_world_inv_inertia(
    qx: Float32, qy: Float32, qz: Float32, qw: Float32,
    iix: Float32, iiy: Float32, iiz: Float32,
    tx: Float32, ty: Float32, tz: Float32,
) -> Tuple[Float32, Float32, Float32]:
    """Computes `(R * diag(inv_I) * R^T) * torque` in 6-DOF world space."""
    var loc = _quat_rotate_inv(qx, qy, qz, qw, tx, ty, tz)
    return _quat_rotate(qx, qy, qz, qw, loc[0] * iix, loc[1] * iiy, loc[2] * iiz)


@fieldwise_init
struct WasmInputState(Copyable, Movable):
    """Unified Gamepad, Multi-Touch, Virtual Dual-Stick & Gyroscope input ABI."""
    var pad_lx: Float32
    var pad_ly: Float32
    var pad_rx: Float32
    var pad_ry: Float32
    var buttons: UInt32
    var gyro_x: Float32
    var gyro_y: Float32
    var gyro_z: Float32
    var gyro_w: Float32
    var vstick_lx: Float32
    var vstick_ly: Float32
    var vstick_rx: Float32
    var vstick_ry: Float32
    var touch_active: Array[UInt8, WASM_MAX_TOUCHES]
    var touch_x: Array[Float32, WASM_MAX_TOUCHES]
    var touch_y: Array[Float32, WASM_MAX_TOUCHES]
    var rumble_low: Float32
    var rumble_high: Float32
    var rumble_ms: Float32

    def __init__(out self):
        self.pad_lx = 0.0
        self.pad_ly = 0.0
        self.pad_rx = 0.0
        self.pad_ry = 0.0
        self.buttons = 0
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.gyro_w = 1.0
        self.vstick_lx = 0.0
        self.vstick_ly = 0.0
        self.vstick_rx = 0.0
        self.vstick_ry = 0.0
        self.touch_active = Array[UInt8, WASM_MAX_TOUCHES](fill=0)
        self.touch_x = Array[Float32, WASM_MAX_TOUCHES](fill=0.0)
        self.touch_y = Array[Float32, WASM_MAX_TOUCHES](fill=0.0)
        self.rumble_low = 0.0
        self.rumble_high = 0.0
        self.rumble_ms = 0.0

    @always_inline
    def move_x(self) -> Float32:
        var v = self.pad_lx + self.vstick_lx
        return _wf_clamp(v, -1.0, 1.0, 0.0)

    @always_inline
    def move_y(self) -> Float32:
        var v = self.pad_ly + self.vstick_ly
        return _wf_clamp(v, -1.0, 1.0, 0.0)


@fieldwise_init
struct WasmVehicle(Copyable, Movable):
    """6-DOF 4-wheel raycast suspension + Ackermann steering vehicle attached to an entity."""
    var active: UInt8
    var entity_slot: Int32
    var wheelbase: Float32
    var track_width: Float32
    var rest_length: Float32
    var stiffness: Float32
    var damping: Float32
    var max_drive_force: Float32
    var max_steer_rad: Float32
    var throttle: Float32
    var steer: Float32
    var brake: Float32
    var wheel_compression: Array[Float32, 4]
    var wheel_grounded: Array[UInt8, 4]

    def __init__(out self):
        self.active = 0
        self.entity_slot = -1
        self.wheelbase = 2.6
        self.track_width = 1.6
        self.rest_length = 0.55
        self.stiffness = 38.0
        self.damping = 5.5
        self.max_drive_force = 24.0
        self.max_steer_rad = 0.55
        self.throttle = 0.0
        self.steer = 0.0
        self.brake = 0.0
        self.wheel_compression = Array[Float32, 4](fill=0.0)
        self.wheel_grounded = Array[UInt8, 4](fill=0)


@fieldwise_init
struct WasmJoint(Copyable, ImplicitlyCopyable, Movable):
    """Distance / spring-damper constraint between two dynamic rigid bodies."""
    var active: UInt8
    var slot_a: Int32
    var slot_b: Int32
    var rest_length: Float32
    var stiffness: Float32
    var damping: Float32

    def __init__(out self):
        self.active = 0
        self.slot_a = -1
        self.slot_b = -1
        self.rest_length = 1.0
        self.stiffness = 40.0
        self.damping = 4.0


struct WasmWorldRuntime(Movable):
    """Zero-allocation freestanding Arena-ECS + 6-DOF Physics World Runtime."""
    # Arena-ECS handle bookkeeping
    var generations: Array[UInt32, WASM_MAX_ENTITIES]
    var alive: Array[UInt8, WASM_MAX_ENTITIES]
    var comp_mask: Array[UInt32, WASM_MAX_ENTITIES]
    var draw_id: Array[Int32, WASM_MAX_ENTITIES]
    var alive_count: Int32
    var next_scan_slot: Int32

    # SoA Transform
    var pos_x: Array[Float32, WASM_MAX_ENTITIES]
    var pos_y: Array[Float32, WASM_MAX_ENTITIES]
    var pos_z: Array[Float32, WASM_MAX_ENTITIES]
    var rot_x: Array[Float32, WASM_MAX_ENTITIES]
    var rot_y: Array[Float32, WASM_MAX_ENTITIES]
    var rot_z: Array[Float32, WASM_MAX_ENTITIES]
    var rot_w: Array[Float32, WASM_MAX_ENTITIES]
    var scale_x: Array[Float32, WASM_MAX_ENTITIES]
    var scale_y: Array[Float32, WASM_MAX_ENTITIES]
    var scale_z: Array[Float32, WASM_MAX_ENTITIES]

    # SoA 6-DOF RigidBody
    var vel_x: Array[Float32, WASM_MAX_ENTITIES]
    var vel_y: Array[Float32, WASM_MAX_ENTITIES]
    var vel_z: Array[Float32, WASM_MAX_ENTITIES]
    var ang_x: Array[Float32, WASM_MAX_ENTITIES]
    var ang_y: Array[Float32, WASM_MAX_ENTITIES]
    var ang_z: Array[Float32, WASM_MAX_ENTITIES]
    var inv_mass: Array[Float32, WASM_MAX_ENTITIES]
    var inv_ix: Array[Float32, WASM_MAX_ENTITIES]
    var inv_iy: Array[Float32, WASM_MAX_ENTITIES]
    var inv_iz: Array[Float32, WASM_MAX_ENTITIES]
    var restitution: Array[Float32, WASM_MAX_ENTITIES]
    var friction: Array[Float32, WASM_MAX_ENTITIES]
    var sleeping: Array[UInt8, WASM_MAX_ENTITIES]
    var sleep_timer: Array[Float32, WASM_MAX_ENTITIES]
    var grounded: Array[UInt8, WASM_MAX_ENTITIES]

    # SoA Collider
    var shape_kind: Array[Int32, WASM_MAX_ENTITIES]
    var half_x: Array[Float32, WASM_MAX_ENTITIES]
    var half_y: Array[Float32, WASM_MAX_ENTITIES]
    var half_z: Array[Float32, WASM_MAX_ENTITIES]

    # SoA Capsule Character Controller (`WASM_COMP_CHARACTER`)
    var char_move_speed: Array[Float32, WASM_MAX_ENTITIES]
    var char_jump_vel: Array[Float32, WASM_MAX_ENTITIES]
    var char_yaw: Array[Float32, WASM_MAX_ENTITIES]

    # Attached freestanding `WasmPcgWorld` linear-memory pointer (0 = flat `ground_y`)
    var pcg_ptr: Int

    # Vehicles & Joints
    var vehicles: Array[WasmVehicle, WASM_MAX_VEHICLES]
    var joints: Array[WasmJoint, WASM_MAX_JOINTS]

    # Unified Input State
    var input: WasmInputState

    # Simulation settings & telemetry
    var gravity_y: Float32
    var ground_y: Float32
    var linear_damping: Float32
    var angular_damping: Float32
    var tick_count: UInt32
    var sim_time: Float32
    var contact_count: Int32
    var broadphase_checks: Int32

    # Fixed-memory 3D spatial-hash broadphase grid (zero heap alloc, O(N) average pair query)
    var bp_head: Array[Int16, WASM_BROADPHASE_BUCKETS]
    var bp_entity: Array[Int16, WASM_BROADPHASE_MAX_NODES]
    var bp_next: Array[Int16, WASM_BROADPHASE_MAX_NODES]
    var bp_seen_stamp: Array[UInt32, WASM_MAX_ENTITIES]
    var bp_stamp_counter: UInt32

    # Packed zero-copy transform slab:
    # 12 f32 per entity: [draw_id, flags, px, py, pz, qx, qy, qz, qw, sx, sy, sz]
    var transform_slab: Array[Float32, WASM_MAX_ENTITIES * WASM_SLAB_FLOATS_PER_ENTITY]
    var transform_slab_count: Int32

    # Freestanding zero-allocation Web Speech accessibility buffer (`flint_speech_*`, #099)
    var speech_buf: Array[UInt8, WASM_SPEECH_MAX_BYTES]
    var speech_len: Int32
    var speech_interrupt: UInt8
    var speech_rate: Float32
    var speech_seq: UInt32
    var speech_cancel_seq: UInt32

    def __init__(out self, gravity_y: Float32 = Float32(-9.81)):
        self.generations = Array[UInt32, WASM_MAX_ENTITIES](fill=1)
        self.alive = Array[UInt8, WASM_MAX_ENTITIES](fill=0)
        self.comp_mask = Array[UInt32, WASM_MAX_ENTITIES](fill=0)
        self.draw_id = Array[Int32, WASM_MAX_ENTITIES](fill=-1)
        self.alive_count = 0
        self.next_scan_slot = 0

        self.pos_x = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.pos_y = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.pos_z = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.rot_x = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.rot_y = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.rot_z = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.rot_w = Array[Float32, WASM_MAX_ENTITIES](fill=1.0)
        self.scale_x = Array[Float32, WASM_MAX_ENTITIES](fill=1.0)
        self.scale_y = Array[Float32, WASM_MAX_ENTITIES](fill=1.0)
        self.scale_z = Array[Float32, WASM_MAX_ENTITIES](fill=1.0)

        self.vel_x = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.vel_y = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.vel_z = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.ang_x = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.ang_y = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.ang_z = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.inv_mass = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.inv_ix = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.inv_iy = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.inv_iz = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.restitution = Array[Float32, WASM_MAX_ENTITIES](fill=0.25)
        self.friction = Array[Float32, WASM_MAX_ENTITIES](fill=0.55)
        self.sleeping = Array[UInt8, WASM_MAX_ENTITIES](fill=0)
        self.sleep_timer = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.grounded = Array[UInt8, WASM_MAX_ENTITIES](fill=0)

        self.shape_kind = Array[Int32, WASM_MAX_ENTITIES](fill=WASM_SHAPE_NONE)
        self.half_x = Array[Float32, WASM_MAX_ENTITIES](fill=0.5)
        self.half_y = Array[Float32, WASM_MAX_ENTITIES](fill=0.5)
        self.half_z = Array[Float32, WASM_MAX_ENTITIES](fill=0.5)
        self.char_move_speed = Array[Float32, WASM_MAX_ENTITIES](fill=6.5)
        self.char_jump_vel = Array[Float32, WASM_MAX_ENTITIES](fill=7.2)
        self.char_yaw = Array[Float32, WASM_MAX_ENTITIES](fill=0.0)
        self.pcg_ptr = 0

        self.vehicles = Array[WasmVehicle, WASM_MAX_VEHICLES](fill=WasmVehicle())
        self.joints = Array[WasmJoint, WASM_MAX_JOINTS](fill=WasmJoint())
        self.input = WasmInputState()

        self.gravity_y = _wf_clamp(gravity_y, -50.0, 50.0, -9.81)
        self.ground_y = 0.0
        self.linear_damping = 0.02
        self.angular_damping = 0.05
        self.tick_count = 0
        self.sim_time = 0.0
        self.contact_count = 0
        self.broadphase_checks = 0
        self.bp_head = Array[Int16, WASM_BROADPHASE_BUCKETS](fill=Int16(-1))
        self.bp_entity = Array[Int16, WASM_BROADPHASE_MAX_NODES](fill=Int16(-1))
        self.bp_next = Array[Int16, WASM_BROADPHASE_MAX_NODES](fill=Int16(-1))
        self.bp_seen_stamp = Array[UInt32, WASM_MAX_ENTITIES](fill=UInt32(0))
        self.bp_stamp_counter = UInt32(0)

        self.transform_slab = Array[Float32, WASM_MAX_ENTITIES * WASM_SLAB_FLOATS_PER_ENTITY](fill=0.0)
        self.transform_slab_count = 0
        self.speech_buf = Array[UInt8, WASM_SPEECH_MAX_BYTES](fill=UInt8(0))
        self.speech_len = 0
        self.speech_interrupt = UInt8(0)
        self.speech_rate = Float32(1.0)
        self.speech_seq = UInt32(0)
        self.speech_cancel_seq = UInt32(0)

    def reset(mut self, gravity_y: Float32 = Float32(-9.81)):
        for i in range(WASM_MAX_ENTITIES):
            self.generations[i] = UInt32(1)
            self.alive[i] = UInt8(0)
            self.comp_mask[i] = UInt32(0)
            self.draw_id[i] = Int32(-1)
            self.pos_x[i] = 0.0; self.pos_y[i] = 0.0; self.pos_z[i] = 0.0
            self.rot_x[i] = 0.0; self.rot_y[i] = 0.0; self.rot_z[i] = 0.0; self.rot_w[i] = 1.0
            self.scale_x[i] = 1.0; self.scale_y[i] = 1.0; self.scale_z[i] = 1.0
            self.vel_x[i] = 0.0; self.vel_y[i] = 0.0; self.vel_z[i] = 0.0
            self.ang_x[i] = 0.0; self.ang_y[i] = 0.0; self.ang_z[i] = 0.0
            self.inv_mass[i] = 0.0
            self.inv_ix[i] = 0.0; self.inv_iy[i] = 0.0; self.inv_iz[i] = 0.0
            self.restitution[i] = 0.25
            self.friction[i] = 0.55
            self.sleeping[i] = UInt8(0)
            self.sleep_timer[i] = 0.0
            self.grounded[i] = UInt8(0)
            self.shape_kind[i] = WASM_SHAPE_NONE
            self.half_x[i] = 0.5; self.half_y[i] = 0.5; self.half_z[i] = 0.5
            self.char_move_speed[i] = 6.5
            self.char_jump_vel[i] = 7.2
            self.char_yaw[i] = 0.0
        self.pcg_ptr = 0
        for v in range(WASM_MAX_VEHICLES):
            self.vehicles[v] = WasmVehicle()
        for j in range(WASM_MAX_JOINTS):
            self.joints[j] = WasmJoint()
        self.input = WasmInputState()
        self.alive_count = 0
        self.next_scan_slot = 0
        self.gravity_y = _wf_clamp(gravity_y, -50.0, 50.0, -9.81)
        self.ground_y = 0.0
        self.linear_damping = 0.02
        self.angular_damping = 0.05
        self.tick_count = 0
        self.sim_time = 0.0
        self.contact_count = 0
        self.transform_slab_count = 0
        for s in range(WASM_SPEECH_MAX_BYTES):
            self.speech_buf[s] = UInt8(0)
        self.speech_len = 0
        self.speech_interrupt = UInt8(0)
        self.speech_rate = Float32(1.0)
        self.speech_seq = UInt32(0)
        self.speech_cancel_seq = UInt32(0)

    @always_inline
    def _encode_handle(self, slot: Int) -> Int32:
        var gen = self.generations[slot] & UInt32(0x7FFF)
        if gen == 0:
            gen = UInt32(1)
        return Int32((gen << 16) | UInt32(slot & 0xFFFF))

    @always_inline
    def resolve_handle(self, handle: Int32) -> Int:
        if handle <= 0:
            return -1
        var h = UInt32(handle)
        var slot = Int(h & UInt32(0xFFFF))
        var gen = (h >> 16) & UInt32(0x7FFF)
        if slot < 0 or slot >= WASM_MAX_ENTITIES:
            return -1
        if self.alive[slot] == 0:
            return -1
        if (self.generations[slot] & UInt32(0x7FFF)) != gen:
            return -1
        return slot

    def is_alive(self, handle: Int32) -> Bool:
        return self.resolve_handle(handle) >= 0

    def spawn_body(
        mut self,
        draw_id: Int32,
        shape: Int32,
        px: Float32, py: Float32, pz: Float32,
        hx: Float32, hy: Float32, hz: Float32,
        mass: Float32,
    ) -> Int32:
        """Spawns a generational 6-DOF rigid body entity in O(1) amortized time."""
        var chosen = -1
        var start = Int(self.next_scan_slot)
        for offset in range(WASM_MAX_ENTITIES):
            var s = (start + offset) % WASM_MAX_ENTITIES
            if self.alive[s] == 0:
                chosen = s
                self.next_scan_slot = Int32((s + 1) % WASM_MAX_ENTITIES)
                break
        if chosen < 0:
            return Int32(0)

        self.alive[chosen] = UInt8(1)
        self.alive_count += 1
        var mask = WASM_COMP_TRANSFORM | WASM_COMP_RIGIDBODY | WASM_COMP_COLLIDER
        if draw_id >= 0:
            mask |= WASM_COMP_RENDER
        self.comp_mask[chosen] = mask
        self.draw_id[chosen] = draw_id

        self.pos_x[chosen] = _wf_safe(px)
        self.pos_y[chosen] = _wf_safe(py)
        self.pos_z[chosen] = _wf_safe(pz)
        self.rot_x[chosen] = 0.0
        self.rot_y[chosen] = 0.0
        self.rot_z[chosen] = 0.0
        self.rot_w[chosen] = 1.0
        self.scale_x[chosen] = 1.0
        self.scale_y[chosen] = 1.0
        self.scale_z[chosen] = 1.0

        self.vel_x[chosen] = 0.0
        self.vel_y[chosen] = 0.0
        self.vel_z[chosen] = 0.0
        self.ang_x[chosen] = 0.0
        self.ang_y[chosen] = 0.0
        self.ang_z[chosen] = 0.0

        var shx = max(Float32(0.02), _wf_safe(hx, 0.5))
        var shy = max(Float32(0.02), _wf_safe(hy, 0.5))
        var shz = max(Float32(0.02), _wf_safe(hz, 0.5))
        self.shape_kind[chosen] = shape
        self.half_x[chosen] = shx
        self.half_y[chosen] = shy
        self.half_z[chosen] = shz

        var m = _wf_safe(mass, 0.0)
        if m > Float32(1e-4):
            self.inv_mass[chosen] = Float32(1.0) / m
            if shape == WASM_SHAPE_SPHERE:
                var i_s = Float32(0.4) * m * shx * shx
                var inv_i = Float32(1.0) / max(Float32(1e-4), i_s)
                self.inv_ix[chosen] = inv_i
                self.inv_iy[chosen] = inv_i
                self.inv_iz[chosen] = inv_i
            elif shape == WASM_SHAPE_CAPSULE:
                var r2 = shx * shx
                var h_full = Float32(2.0) * shy
                var i_xz = m * (Float32(0.25) * r2 + Float32(1.0 / 12.0) * h_full * h_full)
                var i_y = Float32(0.5) * m * r2
                self.inv_ix[chosen] = Float32(1.0) / max(Float32(1e-4), i_xz)
                self.inv_iy[chosen] = Float32(1.0) / max(Float32(1e-4), i_y)
                self.inv_iz[chosen] = Float32(1.0) / max(Float32(1e-4), i_xz)
            else:
                # Box full extents (2*hx, 2*hy, 2*hz): I_x = (1/12)*m*((2*hy)^2 + (2*hz)^2) = (1/3)*m*(hy^2 + hz^2)
                var ix = (m / Float32(3.0)) * (shy * shy + shz * shz)
                var iy = (m / Float32(3.0)) * (shx * shx + shz * shz)
                var iz = (m / Float32(3.0)) * (shx * shx + shy * shy)
                self.inv_ix[chosen] = Float32(1.0) / max(Float32(1e-4), ix)
                self.inv_iy[chosen] = Float32(1.0) / max(Float32(1e-4), iy)
                self.inv_iz[chosen] = Float32(1.0) / max(Float32(1e-4), iz)
        else:
            self.inv_mass[chosen] = 0.0
            self.inv_ix[chosen] = 0.0
            self.inv_iy[chosen] = 0.0
            self.inv_iz[chosen] = 0.0

        self.restitution[chosen] = 0.25
        self.friction[chosen] = 0.55
        self.sleeping[chosen] = UInt8(0)
        self.sleep_timer[chosen] = 0.0
        self.grounded[chosen] = UInt8(0)
        return self._encode_handle(chosen)

    def despawn(mut self, handle: Int32) -> Bool:
        var slot = self.resolve_handle(handle)
        if slot < 0:
            return False
        self.alive[slot] = UInt8(0)
        self.comp_mask[slot] = UInt32(0)
        self.draw_id[slot] = Int32(-1)
        var next_gen = (self.generations[slot] + UInt32(1)) & UInt32(0x7FFF)
        if next_gen == 0:
            next_gen = UInt32(1)
        self.generations[slot] = next_gen
        self.alive_count = max(Int32(0), self.alive_count - 1)
        # Detach any vehicles or joints referencing this slot
        for v in range(WASM_MAX_VEHICLES):
            if self.vehicles[v].active != 0 and Int(self.vehicles[v].entity_slot) == slot:
                self.vehicles[v].active = UInt8(0)
                self.vehicles[v].entity_slot = -1
        for j in range(WASM_MAX_JOINTS):
            if self.joints[j].active != 0 and (
                Int(self.joints[j].slot_a) == slot or Int(self.joints[j].slot_b) == slot
            ):
                self.joints[j].active = UInt8(0)
        return True

    def set_velocity(
        mut self,
        handle: Int32,
        vx: Float32, vy: Float32, vz: Float32,
        wx: Float32, wy: Float32, wz: Float32,
    ) -> Bool:
        var slot = self.resolve_handle(handle)
        if slot < 0:
            return False
        self.vel_x[slot] = _wf_safe(vx)
        self.vel_y[slot] = _wf_safe(vy)
        self.vel_z[slot] = _wf_safe(vz)
        self.ang_x[slot] = _wf_safe(wx)
        self.ang_y[slot] = _wf_safe(wy)
        self.ang_z[slot] = _wf_safe(wz)
        self.sleeping[slot] = UInt8(0)
        self.sleep_timer[slot] = 0.0
        return True

    def apply_impulse_at_offset(
        mut self,
        slot: Int,
        jx: Float32, jy: Float32, jz: Float32,
        rx: Float32, ry: Float32, rz: Float32,
    ):
        var im = self.inv_mass[slot]
        if im <= Float32(0.0):
            return
        self.sleeping[slot] = UInt8(0)
        self.sleep_timer[slot] = 0.0
        self.vel_x[slot] += jx * im
        self.vel_y[slot] += jy * im
        self.vel_z[slot] += jz * im
        # Angular impulse torque = r x J
        var tx = ry * jz - rz * jy
        var ty = rz * jx - rx * jz
        var tz = rx * jy - ry * jx
        var dw = _apply_world_inv_inertia(
            self.rot_x[slot], self.rot_y[slot], self.rot_z[slot], self.rot_w[slot],
            self.inv_ix[slot], self.inv_iy[slot], self.inv_iz[slot],
            tx, ty, tz,
        )
        self.ang_x[slot] += dw[0]
        self.ang_y[slot] += dw[1]
        self.ang_z[slot] += dw[2]

    def apply_impulse(
        mut self,
        handle: Int32,
        jx: Float32, jy: Float32, jz: Float32,
        rx: Float32, ry: Float32, rz: Float32,
    ) -> Bool:
        var slot = self.resolve_handle(handle)
        if slot < 0:
            return False
        self.apply_impulse_at_offset(
            slot,
            _wf_safe(jx), _wf_safe(jy), _wf_safe(jz),
            _wf_safe(rx), _wf_safe(ry), _wf_safe(rz),
        )
        return True

    def attach_vehicle(
        mut self,
        handle: Int32,
        wheelbase: Float32,
        track_width: Float32,
        rest_len: Float32,
        stiffness: Float32,
        damping: Float32,
    ) -> Int32:
        var slot = self.resolve_handle(handle)
        if slot < 0:
            return Int32(-1)
        for v in range(WASM_MAX_VEHICLES):
            if self.vehicles[v].active == 0:
                var veh = WasmVehicle()
                veh.active = UInt8(1)
                veh.entity_slot = Int32(slot)
                veh.wheelbase = _wf_clamp(wheelbase, 0.5, 12.0, 2.6)
                veh.track_width = _wf_clamp(track_width, 0.4, 6.0, 1.6)
                veh.rest_length = _wf_clamp(rest_len, 0.1, 3.0, 0.55)
                veh.stiffness = _wf_clamp(stiffness, 1.0, 500.0, 38.0)
                veh.damping = _wf_clamp(damping, 0.1, 100.0, 5.5)
                self.vehicles[v] = veh^
                self.comp_mask[slot] |= WASM_COMP_VEHICLE
                return Int32(v)
        return Int32(-1)

    def set_vehicle_input(
        mut self, vehicle_idx: Int32, throttle: Float32, steer: Float32, brake: Float32
    ) -> Bool:
        var idx = Int(vehicle_idx)
        if idx < 0 or idx >= WASM_MAX_VEHICLES or self.vehicles[idx].active == 0:
            return False
        self.vehicles[idx].throttle = _wf_clamp(throttle, -1.0, 1.0, 0.0)
        self.vehicles[idx].steer = _wf_clamp(steer, -1.0, 1.0, 0.0)
        self.vehicles[idx].brake = _wf_clamp(brake, 0.0, 1.0, 0.0)
        var slot = Int(self.vehicles[idx].entity_slot)
        if slot >= 0 and slot < WASM_MAX_ENTITIES:
            self.sleeping[slot] = UInt8(0)
            self.sleep_timer[slot] = 0.0
        return True

    def add_joint(
        mut self,
        handle_a: Int32,
        handle_b: Int32,
        rest_length: Float32,
        stiffness: Float32,
        damping: Float32,
    ) -> Int32:
        var sa = self.resolve_handle(handle_a)
        var sb = self.resolve_handle(handle_b)
        if sa < 0 or sb < 0 or sa == sb:
            return Int32(-1)
        for j in range(WASM_MAX_JOINTS):
            if self.joints[j].active == 0:
                self.joints[j] = WasmJoint(
                    UInt8(1),
                    Int32(sa),
                    Int32(sb),
                    _wf_clamp(rest_length, 0.01, 200.0, 1.0),
                    _wf_clamp(stiffness, 0.1, 2000.0, 40.0),
                    _wf_clamp(damping, 0.0, 200.0, 4.0),
                )
                return Int32(j)
        return Int32(-1)

    def _effective_radius(self, slot: Int) -> Float32:
        var kind = self.shape_kind[slot]
        if kind == WASM_SHAPE_SPHERE:
            return self.half_x[slot]
        if kind == WASM_SHAPE_CAPSULE:
            return self.half_x[slot] + self.half_y[slot]
        # Oriented box vertical/support radius estimate
        return max(self.half_x[slot], max(self.half_y[slot], self.half_z[slot]))

    def _support_y_extent(self, slot: Int) -> Float32:
        var kind = self.shape_kind[slot]
        if kind == WASM_SHAPE_SPHERE:
            return self.half_x[slot]
        if kind == WASM_SHAPE_CAPSULE:
            var ax = _quat_rotate(
                self.rot_x[slot], self.rot_y[slot], self.rot_z[slot], self.rot_w[slot],
                0.0, self.half_y[slot], 0.0,
            )
            return abs(ax[1]) + self.half_x[slot]
        # Oriented box exact projection onto world Y axis
        var rx = _quat_rotate(self.rot_x[slot], self.rot_y[slot], self.rot_z[slot], self.rot_w[slot], self.half_x[slot], 0.0, 0.0)
        var ry = _quat_rotate(self.rot_x[slot], self.rot_y[slot], self.rot_z[slot], self.rot_w[slot], 0.0, self.half_y[slot], 0.0)
        var rz = _quat_rotate(self.rot_x[slot], self.rot_y[slot], self.rot_z[slot], self.rot_w[slot], 0.0, 0.0, self.half_z[slot])
        return abs(rx[1]) + abs(ry[1]) + abs(rz[1])

    def _step_vehicles(mut self, dt: Float32):
        for v in range(WASM_MAX_VEHICLES):
            if self.vehicles[v].active == 0:
                continue
            var slot = Int(self.vehicles[v].entity_slot)
            if slot < 0 or slot >= WASM_MAX_ENTITIES or self.alive[slot] == 0:
                continue
            var im = self.inv_mass[slot]
            if im <= Float32(0.0):
                continue

            var qx = self.rot_x[slot]
            var qy = self.rot_y[slot]
            var qz = self.rot_z[slot]
            var qw = self.rot_w[slot]
            var py = self.pos_y[slot]

            var half_wb = self.vehicles[v].wheelbase * Float32(0.5)
            var half_tw = self.vehicles[v].track_width * Float32(0.5)
            var rest = self.vehicles[v].rest_length
            var stiff = self.vehicles[v].stiffness
            var damp = self.vehicles[v].damping
            var steer_ang = self.vehicles[v].steer * self.vehicles[v].max_steer_rad
            var drive_f = self.vehicles[v].throttle * self.vehicles[v].max_drive_force
            var brake_f = self.vehicles[v].brake * self.vehicles[v].max_drive_force * Float32(1.4)

            var up_w = _quat_rotate(qx, qy, qz, qw, 0.0, 1.0, 0.0)
            var fwd_w = _quat_rotate(qx, qy, qz, qw, 0.0, 0.0, -1.0)
            var right_w = _quat_rotate(qx, qy, qz, qw, 1.0, 0.0, 0.0)

            for w_idx in range(4):
                var lx = -half_tw if (w_idx == 0 or w_idx == 2) else half_tw
                var lz = -half_wb if (w_idx < 2) else half_wb
                var ly = -self.half_y[slot] * Float32(0.5)
                var r_w = _quat_rotate(qx, qy, qz, qw, lx, ly, lz)
                var anchor_x = self.pos_x[slot] + r_w[0]
                var anchor_y = py + r_w[1]
                var anchor_z = self.pos_z[slot] + r_w[2]
                var ground_h = self.sample_terrain_height(anchor_x, anchor_z)
                var dist_to_ground = anchor_y - ground_h
                if dist_to_ground < rest:
                    self.vehicles[v].wheel_grounded[w_idx] = UInt8(1)
                    var comp = max(Float32(0.0), rest - dist_to_ground)
                    var prev_comp = self.vehicles[v].wheel_compression[w_idx]
                    var comp_vel = (comp - prev_comp) / max(Float32(1e-4), dt)
                    self.vehicles[v].wheel_compression[w_idx] = comp

                    # Suspension normal force
                    var susp_f = max(Float32(0.0), comp * stiff + comp_vel * damp)
                    # Wheel velocity = v + omega x r
                    var wvx = self.vel_x[slot] + (self.ang_y[slot] * r_w[2] - self.ang_z[slot] * r_w[1])
                    var wvy = self.vel_y[slot] + (self.ang_z[slot] * r_w[0] - self.ang_x[slot] * r_w[2])
                    var wvz = self.vel_z[slot] + (self.ang_x[slot] * r_w[1] - self.ang_y[slot] * r_w[0])
                    _ = wvy

                    # Front wheels steer; rear wheels stay aligned with chassis
                    var c_s = cos(steer_ang) if w_idx < 2 else Float32(1.0)
                    var s_s = sin(steer_ang) if w_idx < 2 else Float32(0.0)
                    var w_fwd_x = fwd_w[0] * c_s + right_w[0] * s_s
                    var w_fwd_y = fwd_w[1] * c_s + right_w[1] * s_s
                    var w_fwd_z = fwd_w[2] * c_s + right_w[2] * s_s
                    var w_lat_x = right_w[0] * c_s - fwd_w[0] * s_s
                    var w_lat_y = right_w[1] * c_s - fwd_w[1] * s_s
                    var w_lat_z = right_w[2] * c_s - fwd_w[2] * s_s

                    var v_fwd = wvx * w_fwd_x + wvy * w_fwd_y + wvz * w_fwd_z
                    var v_lat = wvx * w_lat_x + wvy * w_lat_y + wvz * w_lat_z

                    var lon_f = drive_f * Float32(0.25)
                    if brake_f > Float32(0.01):
                        var sign_v = Float32(1.0) if v_fwd > Float32(0.05) else (Float32(-1.0) if v_fwd < Float32(-0.05) else Float32(0.0))
                        lon_f -= sign_v * brake_f * Float32(0.25)
                    # Lateral Pacejka-style tire grip clamping
                    var max_lat = susp_f * Float32(1.35)
                    var lat_f = _wf_clamp(-v_lat * Float32(6.5), -max_lat, max_lat, 0.0)

                    var fx = (up_w[0] * susp_f + w_fwd_x * lon_f + w_lat_x * lat_f) * dt
                    var fy = (up_w[1] * susp_f + w_fwd_y * lon_f + w_lat_y * lat_f) * dt
                    var fz = (up_w[2] * susp_f + w_fwd_z * lon_f + w_lat_z * lat_f) * dt
                    self.apply_impulse_at_offset(slot, fx, fy, fz, r_w[0], r_w[1], r_w[2])
                    self.grounded[slot] = UInt8(1)
                else:
                    self.vehicles[v].wheel_grounded[w_idx] = UInt8(0)
                    self.vehicles[v].wheel_compression[w_idx] = Float32(0.0)

    def _step_joints(mut self, dt: Float32):
        for j in range(WASM_MAX_JOINTS):
            if self.joints[j].active == 0:
                continue
            var sa = Int(self.joints[j].slot_a)
            var sb = Int(self.joints[j].slot_b)
            if self.alive[sa] == 0 or self.alive[sb] == 0:
                continue
            var dx = self.pos_x[sb] - self.pos_x[sa]
            var dy = self.pos_y[sb] - self.pos_y[sa]
            var dz = self.pos_z[sb] - self.pos_z[sa]
            var dist = sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= Float32(1e-5):
                continue
            var nx = dx / dist
            var ny = dy / dist
            var nz = dz / dist
            var err = dist - self.joints[j].rest_length
            var rvx = self.vel_x[sb] - self.vel_x[sa]
            var rvy = self.vel_y[sb] - self.vel_y[sa]
            var rvz = self.vel_z[sb] - self.vel_z[sa]
            var rel_v = rvx * nx + rvy * ny + rvz * nz
            var f = (err * self.joints[j].stiffness + rel_v * self.joints[j].damping) * dt
            self.apply_impulse_at_offset(sa, nx * f, ny * f, nz * f, 0.0, 0.0, 0.0)
            self.apply_impulse_at_offset(sb, -nx * f, -ny * f, -nz * f, 0.0, 0.0, 0.0)

    def attach_pcg(mut self, pcg_addr: Int):
        """Attaches a cooked `WasmPcgWorld` in linear memory for terrain heightfield & SDF rock/arch collision."""
        self.pcg_ptr = pcg_addr

    @always_inline
    def sample_terrain_height(self, wx: Float32, wz: Float32) -> Float32:
        """Queries attached `WasmPcgWorld.sample_height(wx, wz)` or falls back to flat `self.ground_y`."""
        if self.pcg_ptr != 0:
            return Pointer[WasmPcgStorage, MutAnyOrigin](unsafe_from_address=self.pcg_ptr)[unsafe_offset=0].sample_height(wx, wz)
        return self.ground_y

    @always_inline
    def eval_sdf(self, wx: Float32, wy: Float32, wz: Float32) -> Float32:
        """Queries attached `WasmPcgWorld.eval_sdf(wx, wy, wz)` or flat ground plane SDF."""
        if self.pcg_ptr != 0:
            return Pointer[WasmPcgStorage, MutAnyOrigin](unsafe_from_address=self.pcg_ptr)[unsafe_offset=0].eval_sdf(wx, wy, wz)
        return wy - self.ground_y

    @always_inline
    def eval_sdf_normal(self, wx: Float32, wy: Float32, wz: Float32) -> Tuple[Float32, Float32, Float32]:
        if self.pcg_ptr != 0:
            return Pointer[WasmPcgStorage, MutAnyOrigin](unsafe_from_address=self.pcg_ptr)[unsafe_offset=0].eval_sdf_normal(wx, wy, wz)
        return (Float32(0.0), Float32(1.0), Float32(0.0))

    def spawn_character(
        mut self,
        draw_id: Int32,
        px: Float32, py: Float32, pz: Float32,
        radius: Float32 = 0.4,
        half_height: Float32 = 0.9,
        move_speed: Float32 = 6.5,
        jump_vel: Float32 = 7.2,
    ) -> Int32:
        """Spawns a capsule character controller entity (`WASM_COMP_CHARACTER`) grounded over terrain & SDF props."""
        var r = _wf_clamp(radius, 0.15, 2.0, 0.4)
        var hh = _wf_clamp(half_height, 0.25, 4.0, 0.9)
        var handle = self.spawn_body(draw_id, WASM_SHAPE_CAPSULE, px, py, pz, r, hh, r, Float32(75.0))
        var slot = self.resolve_handle(handle)
        if slot < 0:
            return Int32(0)
        self.comp_mask[slot] |= WASM_COMP_CHARACTER
        # Lock upright capsule inertia so characters do not topple sideways
        self.inv_ix[slot] = 0.0
        self.inv_iy[slot] = 0.0
        self.inv_iz[slot] = 0.0
        self.restitution[slot] = 0.0
        self.char_move_speed[slot] = _wf_clamp(move_speed, 0.5, 40.0, 6.5)
        self.char_jump_vel[slot] = _wf_clamp(jump_vel, 0.0, 30.0, 7.2)
        self.char_yaw[slot] = 0.0
        return handle

    def step_character(mut self, handle: Int32, dt_in: Float32) -> Bool:
        """Steps a capsule character controller from `WasmInputState` with terrain + `WasmPcgWorld` SDF sliding."""
        var slot = self.resolve_handle(handle)
        if slot < 0 or (self.comp_mask[slot] & WASM_COMP_CHARACTER) == 0:
            return False
        var dt = _wf_clamp(dt_in, Float32(1.0 / 240.0), Float32(1.0 / 15.0), WASM_FIXED_DT)
        self.sleeping[slot] = UInt8(0)
        self.sleep_timer[slot] = 0.0

        # Yaw steering from right stick + desired horizontal locomotion from left stick / virtual stick
        var look_x = _wf_clamp(self.input.pad_rx + self.input.vstick_rx, -1.0, 1.0, 0.0)
        self.char_yaw[slot] += look_x * Float32(2.4) * dt
        var yaw = self.char_yaw[slot]
        var cy = cos(yaw)
        var sy = sin(yaw)
        var mx = self.input.move_x()
        var my = self.input.move_y()
        var spd = self.char_move_speed[slot]
        # Forward = (-sin(yaw), 0, -cos(yaw)), Right = (cos(yaw), 0, -sin(yaw))
        var wish_vx = (mx * cy - my * sy) * spd
        var wish_vz = (-mx * sy - my * cy) * spd
        var blend = min(Float32(1.0), dt * (Float32(14.0) if self.grounded[slot] != 0 else Float32(4.0)))
        self.vel_x[slot] += (wish_vx - self.vel_x[slot]) * blend
        self.vel_z[slot] += (wish_vz - self.vel_z[slot]) * blend

        # Jump button (bit 0) when grounded
        if self.grounded[slot] != 0 and (self.input.buttons & UInt32(1)) != 0:
            self.vel_y[slot] = self.char_jump_vel[slot]
            self.grounded[slot] = UInt8(0)

        # Keep upright yaw orientation quaternion
        var half_yaw = yaw * Float32(0.5)
        self.rot_x[slot] = 0.0
        self.rot_y[slot] = sin(half_yaw)
        self.rot_z[slot] = 0.0
        self.rot_w[slot] = cos(half_yaw)
        self.ang_x[slot] = 0.0; self.ang_y[slot] = 0.0; self.ang_z[slot] = 0.0

        # Resolve SDF rock/arch wall push-out & tangent velocity slide
        if self.pcg_ptr != 0:
            var rad = max(Float32(0.15), self.half_x[slot])
            var d = self.eval_sdf(self.pos_x[slot], self.pos_y[slot], self.pos_z[slot])
            if d < rad:
                var n = self.eval_sdf_normal(self.pos_x[slot], self.pos_y[slot], self.pos_z[slot])
                var pen = rad - d
                self.pos_x[slot] += n[0] * pen
                self.pos_y[slot] += n[1] * pen
                self.pos_z[slot] += n[2] * pen
                var vn = self.vel_x[slot] * n[0] + self.vel_y[slot] * n[1] + self.vel_z[slot] * n[2]
                if vn < Float32(0.0):
                    self.vel_x[slot] -= n[0] * vn
                    self.vel_y[slot] -= n[1] * vn
                    self.vel_z[slot] -= n[2] * vn
                if n[1] > Float32(0.55):
                    self.grounded[slot] = UInt8(1)
        return True

    @always_inline
    def _bp_bucket(self, cx: Int, cy: Int, cz: Int) -> Int:
        var h = (UInt32(cx) * UInt32(73856093)) ^ (UInt32(cy) * UInt32(19349663)) ^ (UInt32(cz) * UInt32(83492791))
        return Int(h & UInt32(WASM_BROADPHASE_BUCKETS - 1))

    @always_inline
    def _bp_coord(self, v: Float32) -> Int:
        var scaled = v * (Float32(1.0) / WASM_BROADPHASE_CELL_SIZE)
        var iv = Int(scaled)
        if Float32(iv) > scaled:
            iv -= 1
        return iv

    def _solve_pair_narrowphase(mut self, i: Int, k: Int):
        var ima = self.inv_mass[i]
        var imb = self.inv_mass[k]
        if ima <= Float32(0.0) and imb <= Float32(0.0):
            return
        if self.sleeping[i] != 0 and self.sleeping[k] != 0:
            return
        self.broadphase_checks += 1

        var dx = self.pos_x[k] - self.pos_x[i]
        var dy = self.pos_y[k] - self.pos_y[i]
        var dz = self.pos_z[k] - self.pos_z[i]
        var ra = self._effective_radius(i)
        var rb = self._effective_radius(k)
        var sum_r = ra + rb
        var dist_sq = dx * dx + dy * dy + dz * dz
        if dist_sq >= sum_r * sum_r:
            return

        var nx: Float32
        var ny: Float32
        var nz: Float32
        var pen: Float32

        if self.shape_kind[i] == WASM_SHAPE_BOX and self.shape_kind[k] == WASM_SHAPE_BOX:
            var ox = (self.half_x[i] + self.half_x[k]) - abs(dx)
            var oy = (self.half_y[i] + self.half_y[k]) - abs(dy)
            var oz = (self.half_z[i] + self.half_z[k]) - abs(dz)
            if ox <= Float32(0.0) or oy <= Float32(0.0) or oz <= Float32(0.0):
                return
            if ox <= oy and ox <= oz:
                pen = ox
                nx = Float32(1.0) if dx >= Float32(0.0) else Float32(-1.0)
                ny = 0.0; nz = 0.0
            elif oy <= oz:
                pen = oy
                nx = 0.0
                ny = Float32(1.0) if dy >= Float32(0.0) else Float32(-1.0)
                nz = 0.0
            else:
                pen = oz
                nx = 0.0; ny = 0.0
                nz = Float32(1.0) if dz >= Float32(0.0) else Float32(-1.0)
        else:
            var dist = sqrt(max(Float32(1e-8), dist_sq))
            nx = dx / dist
            ny = dy / dist
            nz = dz / dist
            pen = sum_r - dist

        if pen <= Float32(0.0):
            return
        self.contact_count += 1
        var inv_sum = ima + imb
        var corr = (pen * Float32(0.8)) / inv_sum
        self.pos_x[i] -= nx * corr * ima
        self.pos_y[i] -= ny * corr * ima
        self.pos_z[i] -= nz * corr * ima
        self.pos_x[k] += nx * corr * imb
        self.pos_y[k] += ny * corr * imb
        self.pos_z[k] += nz * corr * imb

        var rvx = self.vel_x[k] - self.vel_x[i]
        var rvy = self.vel_y[k] - self.vel_y[i]
        var rvz = self.vel_z[k] - self.vel_z[i]
        var vn = rvx * nx + rvy * ny + rvz * nz
        if vn < Float32(0.0):
            var e = min(self.restitution[i], self.restitution[k])
            var jn = -(Float32(1.0) + e) * vn / inv_sum
            var rax = nx * ra * Float32(0.5)
            var ray = ny * ra * Float32(0.5)
            var raz = nz * ra * Float32(0.5)
            var rbx = -nx * rb * Float32(0.5)
            var rby = -ny * rb * Float32(0.5)
            var rbz = -nz * rb * Float32(0.5)
            self.apply_impulse_at_offset(i, -nx * jn, -ny * jn, -nz * jn, rax, ray, raz)
            self.apply_impulse_at_offset(k, nx * jn, ny * jn, nz * jn, rbx, rby, rbz)

    def _solve_ground_and_pairs(mut self, dt: Float32):
        _ = dt
        self.contact_count = 0
        self.broadphase_checks = 0
        # 1. Terrain heightfield + PCG SDF rock/arch contacts with 6-DOF angular friction response
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or self.inv_mass[i] <= Float32(0.0):
                continue
            var ext_y = self._support_y_extent(i)
            var ground_h = self.sample_terrain_height(self.pos_x[i], self.pos_z[i])
            var bottom_y = self.pos_y[i] - ext_y
            if bottom_y < ground_h:
                var pen = ground_h - bottom_y
                self.pos_y[i] += pen * Float32(0.85)
                self.grounded[i] = UInt8(1)
                self.contact_count += 1
                var ry = -ext_y
                var vy = self.vel_y[i]
                if vy < Float32(0.0):
                    var e = self.restitution[i] if abs(vy) > Float32(0.6) else Float32(0.0)
                    var jn = -(Float32(1.0) + e) * vy / self.inv_mass[i]
                    self.apply_impulse_at_offset(i, 0.0, jn, 0.0, 0.0, ry, 0.0)
                    # Tangential Coulomb friction at terrain contact
                    var vt_x = self.vel_x[i] - self.ang_z[i] * ry
                    var vt_z = self.vel_z[i] + self.ang_x[i] * ry
                    var vt_mag = sqrt(vt_x * vt_x + vt_z * vt_z)
                    if vt_mag > Float32(1e-4):
                        var max_jt = self.friction[i] * jn
                        var jt = min(max_jt, vt_mag / self.inv_mass[i])
                        var tx = -vt_x / vt_mag
                        var tz = -vt_z / vt_mag
                        self.apply_impulse_at_offset(i, tx * jt, 0.0, tz * jt, 0.0, ry, 0.0)

            # Analytic SDF rock/arch narrowphase when a `WasmPcgWorld` is attached
            if self.pcg_ptr != 0:
                var rad = self._effective_radius(i)
                var sdf_d = self.eval_sdf(self.pos_x[i], self.pos_y[i], self.pos_z[i])
                if sdf_d < rad:
                    var n = self.eval_sdf_normal(self.pos_x[i], self.pos_y[i], self.pos_z[i])
                    var pen = rad - sdf_d
                    self.pos_x[i] += n[0] * pen * Float32(0.85)
                    self.pos_y[i] += n[1] * pen * Float32(0.85)
                    self.pos_z[i] += n[2] * pen * Float32(0.85)
                    self.contact_count += 1
                    if n[1] > Float32(0.5):
                        self.grounded[i] = UInt8(1)
                    var vn = self.vel_x[i] * n[0] + self.vel_y[i] * n[1] + self.vel_z[i] * n[2]
                    if vn < Float32(0.0):
                        var e = self.restitution[i] if abs(vn) > Float32(0.6) else Float32(0.0)
                        var jn = -(Float32(1.0) + e) * vn / self.inv_mass[i]
                        self.apply_impulse_at_offset(i, n[0] * jn, n[1] * jn, n[2] * jn, -n[0] * rad, -n[1] * rad, -n[2] * rad)

        # 2. Fixed-memory 3D spatial-hash broadphase -> narrowphase impulse resolution
        for b in range(WASM_BROADPHASE_BUCKETS):
            self.bp_head[b] = Int16(-1)
        var node_cursor = 0
        var overflowed = False
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or (self.comp_mask[i] & WASM_COMP_COLLIDER) == 0:
                continue
            var r = self._effective_radius(i)
            var min_cx = self._bp_coord(self.pos_x[i] - r)
            var max_cx = self._bp_coord(self.pos_x[i] + r)
            var min_cy = self._bp_coord(self.pos_y[i] - r)
            var max_cy = self._bp_coord(self.pos_y[i] + r)
            var min_cz = self._bp_coord(self.pos_z[i] - r)
            var max_cz = self._bp_coord(self.pos_z[i] + r)
            # Clamp huge bodies to a 3x3x3 span around center to prevent node exhaustion
            if max_cx - min_cx > 2 or max_cy - min_cy > 2 or max_cz - min_cz > 2:
                overflowed = True
                break
            for cx in range(min_cx, max_cx + 1):
                for cy in range(min_cy, max_cy + 1):
                    for cz in range(min_cz, max_cz + 1):
                        if node_cursor >= WASM_BROADPHASE_MAX_NODES:
                            overflowed = True
                            break
                        var bkt = self._bp_bucket(cx, cy, cz)
                        self.bp_entity[node_cursor] = Int16(i)
                        self.bp_next[node_cursor] = self.bp_head[bkt]
                        self.bp_head[bkt] = Int16(node_cursor)
                        node_cursor += 1
                    if overflowed:
                        break
                if overflowed:
                    break
            if overflowed:
                break

        if overflowed:
            # Conservative fallback only when an oversized collider exceeds the spatial grid budget
            for i in range(WASM_MAX_ENTITIES):
                if self.alive[i] == 0 or (self.comp_mask[i] & WASM_COMP_COLLIDER) == 0:
                    continue
                for k in range(i + 1, WASM_MAX_ENTITIES):
                    if self.alive[k] == 0 or (self.comp_mask[k] & WASM_COMP_COLLIDER) == 0:
                        continue
                    self._solve_pair_narrowphase(i, k)
            return

        # Query overlapping cells for each alive collider; deduplicate candidate pairs with `bp_seen_stamp`
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or (self.comp_mask[i] & WASM_COMP_COLLIDER) == 0:
                continue
            self.bp_stamp_counter += UInt32(1)
            if self.bp_stamp_counter == UInt32(0):
                for z in range(WASM_MAX_ENTITIES):
                    self.bp_seen_stamp[z] = UInt32(0)
                self.bp_stamp_counter = UInt32(1)
            var stamp = self.bp_stamp_counter
            var r = self._effective_radius(i)
            var min_cx = self._bp_coord(self.pos_x[i] - r)
            var max_cx = self._bp_coord(self.pos_x[i] + r)
            var min_cy = self._bp_coord(self.pos_y[i] - r)
            var max_cy = self._bp_coord(self.pos_y[i] + r)
            var min_cz = self._bp_coord(self.pos_z[i] - r)
            var max_cz = self._bp_coord(self.pos_z[i] + r)
            for cx in range(min_cx, max_cx + 1):
                for cy in range(min_cy, max_cy + 1):
                    for cz in range(min_cz, max_cz + 1):
                        var cur = Int(self.bp_head[self._bp_bucket(cx, cy, cz)])
                        while cur >= 0:
                            var k = Int(self.bp_entity[cur])
                            if k > i and self.bp_seen_stamp[k] != stamp:
                                self.bp_seen_stamp[k] = stamp
                                self._solve_pair_narrowphase(i, k)
                            cur = Int(self.bp_next[cur])

    def _pack_transform_slab(mut self):
        var count = 0
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or (self.comp_mask[i] & WASM_COMP_RENDER) == 0:
                continue
            var base = count * WASM_SLAB_FLOATS_PER_ENTITY
            self.transform_slab[base + 0] = Float32(self.draw_id[i])
            self.transform_slab[base + 1] = Float32(Int(self.comp_mask[i]))
            self.transform_slab[base + 2] = self.pos_x[i]
            self.transform_slab[base + 3] = self.pos_y[i]
            self.transform_slab[base + 4] = self.pos_z[i]
            self.transform_slab[base + 5] = self.rot_x[i]
            self.transform_slab[base + 6] = self.rot_y[i]
            self.transform_slab[base + 7] = self.rot_z[i]
            self.transform_slab[base + 8] = self.rot_w[i]
            self.transform_slab[base + 9] = self.scale_x[i]
            self.transform_slab[base + 10] = self.scale_y[i]
            self.transform_slab[base + 11] = self.scale_z[i]
            count += 1
        self.transform_slab_count = Int32(count)

    def step(mut self, dt_in: Float32) -> Int32:
        """Advances deterministic 6-DOF physics, vehicles, joints, and packs transform slab."""
        var dt = _wf_clamp(dt_in, Float32(1.0 / 240.0), Float32(1.0 / 15.0), WASM_FIXED_DT)
        var lin_damp = max(Float32(0.0), Float32(1.0) - self.linear_damping * dt)
        var ang_damp = max(Float32(0.0), Float32(1.0) - self.angular_damping * dt)

        # 0. Capsule character controller locomotion & jump (uses previous step's grounded contact)
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] != 0 and (self.comp_mask[i] & WASM_COMP_CHARACTER) != 0:
                _ = self.step_character(self._encode_handle(i), dt)

        # 1. Gravity + damping
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0:
                continue
            self.grounded[i] = UInt8(0)
            if self.inv_mass[i] <= Float32(0.0) or self.sleeping[i] != 0:
                continue
            self.vel_y[i] += self.gravity_y * dt
            self.vel_x[i] *= lin_damp
            self.vel_y[i] *= lin_damp
            self.vel_z[i] *= lin_damp
            self.ang_x[i] *= ang_damp
            self.ang_y[i] *= ang_damp
            self.ang_z[i] *= ang_damp

        # 2. Raycast vehicles & spring joints
        self._step_vehicles(dt)
        self._step_joints(dt)

        # 3. Integrate 6-DOF linear & quaternion angular motion
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or self.inv_mass[i] <= Float32(0.0) or self.sleeping[i] != 0:
                continue
            self.pos_x[i] += self.vel_x[i] * dt
            self.pos_y[i] += self.vel_y[i] * dt
            self.pos_z[i] += self.vel_z[i] * dt

            # dq/dt = 0.5 * (wx, wy, wz, 0) * q
            var wx = self.ang_x[i]
            var wy = self.ang_y[i]
            var wz = self.ang_z[i]
            var qx = self.rot_x[i]
            var qy = self.rot_y[i]
            var qz = self.rot_z[i]
            var qw = self.rot_w[i]
            var half_dt = Float32(0.5) * dt
            var dqx = half_dt * (wx * qw + wy * qz - wz * qy)
            var dqy = half_dt * (wy * qw + wz * qx - wx * qz)
            var dqz = half_dt * (wz * qw + wx * qy - wy * qx)
            var dqw = half_dt * (-wx * qx - wy * qy - wz * qz)
            var qn = _quat_normalize(qx + dqx, qy + dqy, qz + dqz, qw + dqw)
            self.rot_x[i] = qn[0]
            self.rot_y[i] = qn[1]
            self.rot_z[i] = qn[2]
            self.rot_w[i] = qn[3]

        # 4. Contacts & positional correction
        self._solve_ground_and_pairs(dt)

        # 5. Sleep island bookkeeping
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0 or self.inv_mass[i] <= Float32(0.0):
                continue
            if (self.comp_mask[i] & WASM_COMP_VEHICLE) != 0:
                continue
            var lin_sq = self.vel_x[i] * self.vel_x[i] + self.vel_y[i] * self.vel_y[i] + self.vel_z[i] * self.vel_z[i]
            var ang_sq = self.ang_x[i] * self.ang_x[i] + self.ang_y[i] * self.ang_y[i] + self.ang_z[i] * self.ang_z[i]
            if self.grounded[i] != 0 and lin_sq < WASM_SLEEP_LIN_SQ and ang_sq < WASM_SLEEP_ANG_SQ:
                self.sleep_timer[i] += dt
                if self.sleep_timer[i] >= WASM_SLEEP_TIME_SEC:
                    self.sleeping[i] = UInt8(1)
                    self.vel_x[i] = 0.0; self.vel_y[i] = 0.0; self.vel_z[i] = 0.0
                    self.ang_x[i] = 0.0; self.ang_y[i] = 0.0; self.ang_z[i] = 0.0
            else:
                self.sleep_timer[i] = 0.0

        if self.input.rumble_ms > Float32(0.0):
            self.input.rumble_ms = max(Float32(0.0), self.input.rumble_ms - dt * Float32(1000.0))
            if self.input.rumble_ms <= Float32(0.0):
                self.input.rumble_low = Float32(0.0)
                self.input.rumble_high = Float32(0.0)

        self.tick_count += 1
        self.sim_time += dt
        self._pack_transform_slab()
        return self.transform_slab_count

    def set_haptic_rumble(mut self, low: Float32, high: Float32, duration_ms: Float32) -> Bool:
        """Queues dual-motor gamepad rumble / mobile haptic pulse inside `WasmInputState` (#099, #108)."""
        var l = _wf_clamp(low, Float32(0.0), Float32(1.0), Float32(0.0))
        var h = _wf_clamp(high, Float32(0.0), Float32(1.0), Float32(0.0))
        var ms = _wf_clamp(duration_ms, Float32(0.0), Float32(2000.0), Float32(0.0))
        if ms <= Float32(0.0) or (l <= Float32(0.0) and h <= Float32(0.0)):
            self.clear_haptic_rumble()
            return False
        self.input.rumble_low = l
        self.input.rumble_high = h
        self.input.rumble_ms = ms
        _ = wasm_haptic_rumble(Int32(0), l, h, ms)
        return True

    def clear_haptic_rumble(mut self):
        self.input.rumble_low = Float32(0.0)
        self.input.rumble_high = Float32(0.0)
        self.input.rumble_ms = Float32(0.0)

    def get_haptic_rumble(self) -> Tuple[Float32, Float32, Float32]:
        return (self.input.rumble_low, self.input.rumble_high, self.input.rumble_ms)

    def consume_haptic_rumble(mut self, out_ptr: Int) -> Int32:
        if out_ptr == 0:
            return Int32(-1)
        if self.input.rumble_ms <= Float32(0.0):
            return Int32(0)
        var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_ptr)
        dst[unsafe_offset=0] = self.input.rumble_low
        dst[unsafe_offset=1] = self.input.rumble_high
        dst[unsafe_offset=2] = self.input.rumble_ms
        self.clear_haptic_rumble()
        return Int32(1)

    def queue_speech(
        mut self, text_ptr: Int, text_len: Int32, interrupt: Int32 = 0, rate: Float32 = Float32(1.0)
    ) -> Int32:
        """Queues a UTF-8 screen-reader utterance in linear memory and forwards to browser Web Speech (#099)."""
        if text_ptr == 0 or text_len <= Int32(0):
            return Int32(0)
        var n = min(WASM_SPEECH_MAX_BYTES, Int(text_len))
        var src = Pointer[UInt8, AnyOrigin[mut=False]](unsafe_from_address=text_ptr)
        for i in range(n):
            self.speech_buf[i] = src[unsafe_offset=i]
        self.speech_len = Int32(n)
        self.speech_interrupt = UInt8(1) if interrupt != Int32(0) else UInt8(0)
        self.speech_rate = _wf_clamp(rate, Float32(0.5), Float32(2.0), Float32(1.0))
        self.speech_seq += UInt32(1)
        _ = wasm_speech_speak(Int(Pointer(to=self.speech_buf[0])), self.speech_len, Int32(self.speech_interrupt), self.speech_rate)
        return self.speech_len

    def cancel_speech(mut self) -> Int32:
        self.speech_len = Int32(0)
        self.speech_interrupt = UInt8(0)
        self.speech_cancel_seq += UInt32(1)
        _ = wasm_speech_cancel()
        return Int32(self.speech_cancel_seq)

    def consume_speech(mut self, out_ptr: Int, max_bytes: Int32) -> Int32:
        if out_ptr == 0 or max_bytes <= Int32(0):
            return Int32(-1)
        if self.speech_len <= Int32(0):
            return Int32(0)
        var n = min(Int(self.speech_len), Int(max_bytes))
        var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=out_ptr)
        for i in range(n):
            dst[unsafe_offset=i] = self.speech_buf[i]
        self.speech_len = Int32(0)
        return Int32(n)

    def state_hash(self) -> UInt64:
        """Deterministic FNV-1a 64-bit checksum of all active 6-DOF bodies."""
        var h = UInt64(14695981039346656037)
        h = _fnv1a_u32(h, self.tick_count)
        h = _fnv1a_u32(h, UInt32(self.alive_count))
        for i in range(WASM_MAX_ENTITIES):
            if self.alive[i] == 0:
                continue
            h = _fnv1a_u32(h, UInt32(i))
            h = _fnv1a_u32(h, self.generations[i])
            h = _fnv1a_f32(h, self.pos_x[i])
            h = _fnv1a_f32(h, self.pos_y[i])
            h = _fnv1a_f32(h, self.pos_z[i])
            h = _fnv1a_f32(h, self.rot_x[i])
            h = _fnv1a_f32(h, self.rot_y[i])
            h = _fnv1a_f32(h, self.rot_z[i])
            h = _fnv1a_f32(h, self.rot_w[i])
            h = _fnv1a_f32(h, self.vel_x[i])
            h = _fnv1a_f32(h, self.vel_y[i])
            h = _fnv1a_f32(h, self.vel_z[i])
        return h


# ============================================================================
# Freestanding C-ABI `@export` Entry Points (Native & `wasm32-unknown-unknown`)
# ============================================================================

@export("flint_world_size")
def flint_world_size() abi("C") -> Int32:
    """Returns byte size of `WasmWorldRuntime` for linear-memory placement above `__heap_base`."""
    return Int32(size_of[WasmWorldRuntime]())


@export("flint_world_init")
def flint_world_init(world_ptr: Int, gravity_y: Float32) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.reset(gravity_y)
    return Int32(0)


@export("flint_world_spawn_body")
def flint_world_spawn_body(
    world_ptr: Int,
    draw_id: Int32,
    shape: Int32,
    px: Float32, py: Float32, pz: Float32,
    hx: Float32, hy: Float32, hz: Float32,
    mass: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.spawn_body(draw_id, shape, px, py, pz, hx, hy, hz, mass)


@export("flint_world_despawn")
def flint_world_despawn(world_ptr: Int, handle: Int32) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(1) if w.despawn(handle) else Int32(0)


@export("flint_world_set_velocity")
def flint_world_set_velocity(
    world_ptr: Int,
    handle: Int32,
    vx: Float32, vy: Float32, vz: Float32,
    wx: Float32, wy: Float32, wz: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(0) if w.set_velocity(handle, vx, vy, vz, wx, wy, wz) else Int32(-2)


@export("flint_world_apply_impulse")
def flint_world_apply_impulse(
    world_ptr: Int,
    handle: Int32,
    jx: Float32, jy: Float32, jz: Float32,
    rx: Float32, ry: Float32, rz: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(0) if w.apply_impulse(handle, jx, jy, jz, rx, ry, rz) else Int32(-2)


@export("flint_world_attach_vehicle")
def flint_world_attach_vehicle(
    world_ptr: Int,
    handle: Int32,
    wheelbase: Float32,
    track_width: Float32,
    rest_len: Float32,
    stiffness: Float32,
    damping: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.attach_vehicle(handle, wheelbase, track_width, rest_len, stiffness, damping)


@export("flint_world_set_vehicle_input")
def flint_world_set_vehicle_input(
    world_ptr: Int, vehicle_idx: Int32, throttle: Float32, steer: Float32, brake: Float32
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(0) if w.set_vehicle_input(vehicle_idx, throttle, steer, brake) else Int32(-2)


@export("flint_world_add_joint")
def flint_world_add_joint(
    world_ptr: Int,
    handle_a: Int32,
    handle_b: Int32,
    rest_length: Float32,
    stiffness: Float32,
    damping: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.add_joint(handle_a, handle_b, rest_length, stiffness, damping)


@export("flint_world_set_input")
def flint_world_set_input(
    world_ptr: Int,
    lx: Float32, ly: Float32,
    rx: Float32, ry: Float32,
    buttons: Int32,
    gx: Float32, gy: Float32, gz: Float32, gw: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.input.pad_lx = _wf_clamp(lx, -1.0, 1.0, 0.0)
    w.input.pad_ly = _wf_clamp(ly, -1.0, 1.0, 0.0)
    w.input.pad_rx = _wf_clamp(rx, -1.0, 1.0, 0.0)
    w.input.pad_ry = _wf_clamp(ry, -1.0, 1.0, 0.0)
    w.input.buttons = UInt32(buttons)
    var gq = _quat_normalize(_wf_safe(gx), _wf_safe(gy), _wf_safe(gz), _wf_safe(gw, 1.0))
    w.input.gyro_x = gq[0]
    w.input.gyro_y = gq[1]
    w.input.gyro_z = gq[2]
    w.input.gyro_w = gq[3]
    return Int32(0)


@export("flint_world_set_virtual_stick")
def flint_world_set_virtual_stick(
    world_ptr: Int, lx: Float32, ly: Float32, rx: Float32, ry: Float32
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.input.vstick_lx = _wf_clamp(lx, -1.0, 1.0, 0.0)
    w.input.vstick_ly = _wf_clamp(ly, -1.0, 1.0, 0.0)
    w.input.vstick_rx = _wf_clamp(rx, -1.0, 1.0, 0.0)
    w.input.vstick_ry = _wf_clamp(ry, -1.0, 1.0, 0.0)
    return Int32(0)


@export("flint_world_set_touch")
def flint_world_set_touch(
    world_ptr: Int, finger: Int32, active: Int32, x: Float32, y: Float32
) abi("C") -> Int32:
    if world_ptr == 0 or finger < 0 or Int(finger) >= WASM_MAX_TOUCHES:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    var idx = Int(finger)
    w.input.touch_active[idx] = UInt8(1) if active != 0 else UInt8(0)
    w.input.touch_x[idx] = _wf_clamp(x, 0.0, 1.0, 0.0)
    w.input.touch_y[idx] = _wf_clamp(y, 0.0, 1.0, 0.0)
    return Int32(0)


@export("flint_world_step")
def flint_world_step(world_ptr: Int, dt: Float32) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.step(dt)


@export("flint_world_sync_transforms_ptr")
def flint_world_sync_transforms_ptr(world_ptr: Int) abi("C") -> Int:
    """Returns linear-memory pointer to the packed `Float32` transform slab (12 f32/entity)."""
    if world_ptr == 0:
        return 0
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int(Pointer(to=w.transform_slab[0]))


@export("flint_world_sync_transform_count")
def flint_world_sync_transform_count(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.transform_slab_count


@export("flint_world_state_hash")
def flint_world_state_hash(world_ptr: Int) abi("C") -> UInt64:
    if world_ptr == 0:
        return UInt64(0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.state_hash()


@export("flint_world_alive_count")
def flint_world_alive_count(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.alive_count


@export("flint_world_get_body_pos")
def flint_world_get_body_pos(world_ptr: Int, handle: Int32, out_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0 or out_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    var slot = w.resolve_handle(handle)
    if slot < 0:
        return Int32(-2)
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_ptr)
    dst[unsafe_offset=0] = w.pos_x[slot]
    dst[unsafe_offset=1] = w.pos_y[slot]
    dst[unsafe_offset=2] = w.pos_z[slot]
    return Int32(0)


@export("flint_world_get_body_rot")
def flint_world_get_body_rot(world_ptr: Int, handle: Int32, out_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0 or out_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    var slot = w.resolve_handle(handle)
    if slot < 0:
        return Int32(-2)
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_ptr)
    dst[unsafe_offset=0] = w.rot_x[slot]
    dst[unsafe_offset=1] = w.rot_y[slot]
    dst[unsafe_offset=2] = w.rot_z[slot]
    dst[unsafe_offset=3] = w.rot_w[slot]
    return Int32(0)


# ============================================================================
# Browser Crossplay `flint_net_*` WASM Host Import Hooks & Quantized Pose Sync
# ============================================================================

def wasm_net_join_room(code_ptr: Int, code_len: Int32, relay_ptr: Int, relay_len: Int32) -> Int32:
    """Browser WASM host import hook for `env.flint_net_join_room` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_join_room", Int32](code_ptr, code_len, relay_ptr, relay_len)


def wasm_net_poll() -> Int32:
    """Browser WASM host import hook for `env.flint_net_poll` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_poll", Int32]()


def wasm_net_send(data_ptr: Int, length: Int32) -> Int32:
    """Browser WASM host import hook for `env.flint_net_send` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_send", Int32](data_ptr, length)


def wasm_net_recv(out_ptr: Int, max_bytes: Int32) -> Int32:
    """Browser WASM host import hook for `env.flint_net_recv` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_recv", Int32](out_ptr, max_bytes)


def wasm_net_peer_id() -> Int32:
    """Browser WASM host import hook for `env.flint_net_peer_id` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_peer_id", Int32]()


def wasm_net_state() -> Int32:
    """Browser WASM host import hook for `env.flint_net_state` (`tools/sketch_runtime.js`)."""
    return external_call["flint_net_state", Int32]()


def _wnt_put_u32(dst: Pointer[UInt8, MutAnyOrigin], off: Int, v: UInt32):
    dst[unsafe_offset=off + 0] = UInt8(v & UInt32(0xFF))
    dst[unsafe_offset=off + 1] = UInt8((v >> 8) & UInt32(0xFF))
    dst[unsafe_offset=off + 2] = UInt8((v >> 16) & UInt32(0xFF))
    dst[unsafe_offset=off + 3] = UInt8((v >> 24) & UInt32(0xFF))


def _wnt_get_u32(src: Pointer[UInt8, AnyOrigin[mut=False]], off: Int) -> UInt32:
    return (
        UInt32(src[unsafe_offset=off + 0])
        | (UInt32(src[unsafe_offset=off + 1]) << 8)
        | (UInt32(src[unsafe_offset=off + 2]) << 16)
        | (UInt32(src[unsafe_offset=off + 3]) << 24)
    )


def _wnt_put_f32(dst: Pointer[UInt8, MutAnyOrigin], off: Int, v: Float32):
    _wnt_put_u32(dst, off, bitcast[DType.uint32](v))


def _wnt_get_f32(src: Pointer[UInt8, AnyOrigin[mut=False]], off: Int) -> Float32:
    return bitcast[DType.float32](_wnt_get_u32(src, off))


def pack_world_net_pose_packet(
    w: WasmWorldRuntime,
    peer_id: Int32,
    out_ptr: Int,
    max_bytes: Int32,
) -> Int32:
    """Packs alive dynamic entity poses (draw_id + pos + quat = 32 B/entity) into a compact crossplay packet."""
    if out_ptr == 0 or max_bytes < 16:
        return Int32(0)
    var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=out_ptr)
    var max_entries = (Int(max_bytes) - 12) // 32
    var written = 0
    var off = 12
    for i in range(WASM_MAX_ENTITIES):
        if written >= max_entries:
            break
        if w.alive[i] == 0:
            continue
        _wnt_put_u32(dst, off, UInt32(w.draw_id[i])); off += 4
        _wnt_put_f32(dst, off, w.pos_x[i]); off += 4
        _wnt_put_f32(dst, off, w.pos_y[i]); off += 4
        _wnt_put_f32(dst, off, w.pos_z[i]); off += 4
        _wnt_put_f32(dst, off, w.rot_x[i]); off += 4
        _wnt_put_f32(dst, off, w.rot_y[i]); off += 4
        _wnt_put_f32(dst, off, w.rot_z[i]); off += 4
        _wnt_put_f32(dst, off, w.rot_w[i]); off += 4
        written += 1
    _wnt_put_u32(dst, 0, WASM_NET_PACKET_MAGIC)
    _wnt_put_u32(dst, 4, UInt32(peer_id))
    _wnt_put_u32(dst, 8, UInt32(written))
    return Int32(off)


def apply_world_net_pose_packet(
    mut w: WasmWorldRuntime,
    in_ptr: Int,
    length: Int32,
) -> Int32:
    """Applies a received crossplay pose packet into matching `draw_id` entities and refreshes the slab."""
    if in_ptr == 0 or length < 12:
        return Int32(0)
    var src = Pointer[UInt8, AnyOrigin[mut=False]](unsafe_from_address=in_ptr)
    if _wnt_get_u32(src, 0) != WASM_NET_PACKET_MAGIC:
        return Int32(0)
    var count = Int(_wnt_get_u32(src, 8))
    var applied = 0
    var off = 12
    for _ in range(count):
        if off + 32 > Int(length):
            break
        var target_draw = Int32(_wnt_get_u32(src, off)); off += 4
        var px = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var py = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var pz = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var qx = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var qy = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var qz = _wf_safe(_wnt_get_f32(src, off)); off += 4
        var qw = _wf_safe(_wnt_get_f32(src, off), Float32(1.0)); off += 4
        var qn = _quat_normalize(qx, qy, qz, qw)
        for slot in range(WASM_MAX_ENTITIES):
            if w.alive[slot] != 0 and w.draw_id[slot] == target_draw:
                w.pos_x[slot] = px
                w.pos_y[slot] = py
                w.pos_z[slot] = pz
                w.rot_x[slot] = qn[0]
                w.rot_y[slot] = qn[1]
                w.rot_z[slot] = qn[2]
                w.rot_w[slot] = qn[3]
                applied += 1
                break
    if applied > 0:
        w._pack_transform_slab()
    return Int32(applied)


def wasm_world_net_sync(mut w: WasmWorldRuntime) -> Int32:
    """Exchanges quantized entity pose deltas through the browser `flint_net_*` host import hooks."""
    var st = wasm_net_state()
    if st < 2:
        return Int32(0)
    var buf = Array[UInt8, WASM_NET_MAX_PACKET_BYTES](fill=UInt8(0))
    var ptr = Int(Pointer(to=buf[0]))
    var pid = wasm_net_peer_id()
    var packed = pack_world_net_pose_packet(w, pid, ptr, Int32(WASM_NET_MAX_PACKET_BYTES))
    if packed > 12:
        _ = wasm_net_send(ptr, packed)
    var total_applied = Int32(0)
    var pending = wasm_net_poll()
    var limit = pending if pending < 8 else Int32(8)
    for _ in range(Int(limit)):
        var got = wasm_net_recv(ptr, Int32(WASM_NET_MAX_PACKET_BYTES))
        if got <= 0:
            break
        total_applied += apply_world_net_pose_packet(w, ptr, got)
    return total_applied


@export("wasm_world_net_sync")
def flint_world_net_sync(world_ptr: Int) abi("C") -> Int32:
    """C-ABI WASM export invoking `wasm_world_net_sync` on the world runtime instance."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return wasm_world_net_sync(w)


@export("flint_world_attach_pcg")
def flint_world_attach_pcg(world_ptr: Int, pcg_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.attach_pcg(pcg_ptr)
    return Int32(0)


@export("flint_world_spawn_character")
def flint_world_spawn_character(
    world_ptr: Int,
    draw_id: Int32,
    px: Float32, py: Float32, pz: Float32,
    radius: Float32, half_height: Float32,
    move_speed: Float32, jump_vel: Float32,
) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.spawn_character(draw_id, px, py, pz, radius, half_height, move_speed, jump_vel)


@export("flint_world_step_character")
def flint_world_step_character(world_ptr: Int, handle: Int32, dt: Float32) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(1) if w.step_character(handle, dt) else Int32(0)


@export("flint_world_sample_terrain_height")
def flint_world_sample_terrain_height(world_ptr: Int, wx: Float32, wz: Float32) abi("C") -> Float32:
    if world_ptr == 0:
        return Float32(0.0)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.sample_terrain_height(wx, wz)


@export("flint_world_eval_sdf")
def flint_world_eval_sdf(world_ptr: Int, wx: Float32, wy: Float32, wz: Float32) abi("C") -> Float32:
    if world_ptr == 0:
        return Float32(0.0)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.eval_sdf(wx, wy, wz)


@export("flint_world_broadphase_checks")
def flint_world_broadphase_checks(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.broadphase_checks


@export("flint_world_layout_ptr")
def flint_world_layout_ptr() abi("C") -> Int:
    return compiled_pcg_layout_ptr()


# ============================================================================
# Browser Web Speech (`flint_speech_*`) & Haptic Rumble (`flint_world_*_haptic_rumble`)
# ============================================================================

def wasm_speech_speak(
    text_ptr: Int, text_len: Int32, interrupt: Int32 = 0, rate: Float32 = Float32(1.0)
) -> Int32:
    """Browser WASM host import hook for `env.flint_speech_speak` (`tools/sketch_runtime.js`, #099)."""
    comptime if size_of[Int]() == 4:
        return external_call["flint_speech_speak", Int32](text_ptr, text_len, interrupt, rate)
    else:
        _ = text_ptr
        _ = interrupt
        _ = rate
        return text_len if text_len > Int32(0) else Int32(0)


def wasm_speech_cancel() -> Int32:
    """Browser WASM host import hook for `env.flint_speech_cancel` (`tools/sketch_runtime.js`, #099)."""
    comptime if size_of[Int]() == 4:
        return external_call["flint_speech_cancel", Int32]()
    else:
        return Int32(1)


def wasm_haptic_rumble(pad_idx: Int32, low: Float32, high: Float32, duration_ms: Float32) -> Int32:
    """Browser WASM host import hook for `env.flint_gamepad_rumble` (`tools/sketch_runtime.js`, #108)."""
    comptime if size_of[Int]() == 4:
        return external_call["flint_gamepad_rumble", Int32](pad_idx, low, high, duration_ms)
    else:
        _ = pad_idx
        _ = low
        _ = high
        return Int32(1) if duration_ms > Float32(0.0) else Int32(0)


def wasm_haptic_pulse(duration_ms: Int32) -> Int32:
    """Browser WASM host import hook for `env.flint_haptic_pulse` (`tools/sketch_runtime.js`, #108)."""
    comptime if size_of[Int]() == 4:
        return external_call["flint_haptic_pulse", Int32](duration_ms)
    else:
        return Int32(1) if duration_ms > Int32(0) else Int32(0)


@export("flint_world_set_haptic_rumble")
def flint_world_set_haptic_rumble(
    world_ptr: Int, low: Float32, high: Float32, duration_ms: Float32
) abi("C") -> Int32:
    """Queues dual-motor gamepad rumble / haptic pulse into the WASM world runtime (#108)."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(1) if w.set_haptic_rumble(low, high, duration_ms) else Int32(0)


@export("flint_world_get_haptic_rumble")
def flint_world_get_haptic_rumble(world_ptr: Int, out_ptr: Int) abi("C") -> Int32:
    """Reads active `[low, high, duration_ms]` haptic rumble without clearing it (#108)."""
    if world_ptr == 0 or out_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    var dst = Pointer[Float32, MutAnyOrigin](unsafe_from_address=out_ptr)
    dst[unsafe_offset=0] = w.input.rumble_low
    dst[unsafe_offset=1] = w.input.rumble_high
    dst[unsafe_offset=2] = w.input.rumble_ms
    return Int32(1) if w.input.rumble_ms > Float32(0.0) else Int32(0)


@export("flint_world_consume_haptic_rumble")
def flint_world_consume_haptic_rumble(world_ptr: Int, out_ptr: Int) abi("C") -> Int32:
    """Reads and clears pending `[low, high, duration_ms]` haptic rumble (#108)."""
    if world_ptr == 0 or out_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.consume_haptic_rumble(out_ptr)


@export("flint_world_clear_haptic_rumble")
def flint_world_clear_haptic_rumble(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    w.clear_haptic_rumble()
    return Int32(0)


@export("flint_speech_enqueue")
def flint_speech_enqueue(
    world_ptr: Int, text_ptr: Int, text_len: Int32, interrupt: Int32, rate: Float32
) abi("C") -> Int32:
    """Enqueues UTF-8 accessibility narration into the WASM world runtime & browser Web Speech (#099)."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.queue_speech(text_ptr, text_len, interrupt, rate)


@export("flint_speech_poll")
def flint_speech_poll(world_ptr: Int, out_ptr: Int, max_bytes: Int32) abi("C") -> Int32:
    """Drains the queued UTF-8 narration utterance into `out_ptr` (returns byte count, #099)."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.consume_speech(out_ptr, max_bytes)


@export("flint_speech_clear")
def flint_speech_clear(world_ptr: Int) abi("C") -> Int32:
    """Cancels active & queued Web Speech narration in the WASM world runtime (#099)."""
    if world_ptr == 0:
        return Int32(-1)
    ref w = Pointer[WasmWorldRuntime, MutAnyOrigin](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.cancel_speech()


@export("flint_speech_seq")
def flint_speech_seq(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(w.speech_seq)


@export("flint_speech_rate")
def flint_speech_rate(world_ptr: Int) abi("C") -> Float32:
    if world_ptr == 0:
        return Float32(1.0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return w.speech_rate


@export("flint_speech_interrupt_flag")
def flint_speech_interrupt_flag(world_ptr: Int) abi("C") -> Int32:
    if world_ptr == 0:
        return Int32(0)
    ref w = Pointer[WasmWorldRuntime, AnyOrigin[mut=False]](unsafe_from_address=world_ptr)[unsafe_offset=0]
    return Int32(w.speech_interrupt)
