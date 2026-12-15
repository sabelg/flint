"""Combat-Native Multiplayer Netcode Kit (`flint.net.combat_net`).

Bridges `flint.gameplay.combat` with `flint.net.{lag_comp, prediction, plugin}` and
`flint.assets.flrp_ghost` for responsive, authoritative multiplayer melee & action-RPG combat:
  - `CombatNetStatePod(NetPodComponent)`: compact bit-packed replication codec for
    `CombatStateComponent` (HP, poise, i-frames, hitstop, stagger, combo step, flags, team)
  - `PredictedComboInput(RollbackInput)` & `PredictedMeleeController`: client-side predicted
    melee combo state (`light1 -> light2 -> finisher` + dodge i-frames) over
    `ClientPredictionBuffer` + `VisualSmoother` with deterministic rewind/replay reconciliation
  - `MultiPartHurtboxRig` & `ServerCombatLagCompResolver`: server-authoritative multi-part
    `HurtboxComponent` history ring buffer lag-compensated rewind (up to `250 ms` ping) with
    zone-priority hit resolution (head > torso > limbs), defender dodge fairness arbitrage,
    and bit-identical `evaluate_combat_hit()` delegation
  - `KillcamRecorder`: rolling ring-buffer actor pose recorder emitting automatic `.flrp` V4
    multi-track killcam clips and `<16 KB` `#ghost=` shareable URLs on kill events
  - `CombatNetPlugin(EnginePlugin)` & `CombatNetResource(Resource)`: ready-to-mount ECS plugin.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt
from flint.app.engine_app import (
    EngineApp,
    EnginePlugin,
    FixedTime,
    Resource,
    Resources,
    STAGE_FIXED_UPDATE,
)
from flint.assets.flrp_ghost import (
    GhostPoseSample,
    GhostTrack,
    MAX_GHOST_URL_BYTES,
    encode_flrp_ghost_v4,
    encode_ghost_hash,
)
from flint.core.detmath import det_atan2, det_cos, det_sin, f32_bits
from flint.core.detsort import mix64
from flint.core.jobs import JobPool
from flint.core.math import Quat, Vec3
from flint.ecs.world import Component, Entity, ParallelCommands, STORAGE_SPARSE, STORAGE_TABLE, World, comp_hash64
from flint.gameplay.combat import (
    CombatStateComponent,
    DMG_PHYSICAL,
    DamageEvent,
    HitboxComponent,
    HurtboxComponent,
    evaluate_combat_hit,
    step_combat_tick,
)
from flint.net.bitpack import BitReader, BitWriter
from flint.net.lag_comp import (
    HITBOX_SHAPE_CAPSULE,
    HITBOX_SHAPE_SPHERE,
    HitboxPose,
    HitboxSnapshotRing,
    LagCompHit,
    StaticOcclusionWorld,
)
from flint.net.plugin import NetPodComponent
from flint.net.prediction import (
    ClientPredictionBuffer,
    PredictedState,
    PredictionCollisionWorld,
    PredictionStepper,
    step_kinematic_colliding,
)
from flint.net.rollback import RollbackInput, VisualSmoother
from flint.physics.world import BODY_MOTION_STATIC, PhysicsWorld
from flint.scene.transform_hierarchy import GlobalTransform, LocalTransform

# Hurtbox zone identifiers for multi-part lag-compensated rewind
comptime HURTBOX_ZONE_HEAD: Int = 0
comptime HURTBOX_ZONE_TORSO: Int = 1
comptime HURTBOX_ZONE_LIMB_L: Int = 2
comptime HURTBOX_ZONE_LIMB_R: Int = 3
comptime HURTBOX_ZONE_WEAPON: Int = 4

# Combo input action bitflags
comptime COMBAT_BTN_LIGHT: UInt8 = 1 << 0
comptime COMBAT_BTN_HEAVY: UInt8 = 1 << 1
comptime COMBAT_BTN_DODGE: UInt8 = 1 << 2
comptime COMBAT_BTN_BLOCK: UInt8 = 1 << 3

# Default lag-compensation & killcam limits
comptime COMBAT_DEFAULT_MAX_REWIND_MS: Float64 = 250.0
comptime COMBAT_DEFAULT_FAVOR_DODGE_MS: Float64 = 35.0
comptime COMBAT_KILLCAM_RING_CAP: Int = 160  # 8 s @ 20 Hz


@always_inline
def _cn_fin(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _cn_clamp(v: Float32, lo: Float32, hi: Float32, fallback: Float32) -> Float32:
    if not isfinite(v):
        return fallback
    return max(lo, min(hi, v))


@always_inline
def _yaw_to_quat(yaw: Float32) -> Quat:
    var h = _cn_fin(yaw) * Float32(0.5)
    return Quat(Float32(0.0), det_sin(h), Float32(0.0), det_cos(h))


@always_inline
def _quat_to_yaw(q: Quat) -> Float32:
    var siny = Float32(2.0) * (q.w * q.y + q.x * q.z)
    var cosy = Float32(1.0) - Float32(2.0) * (q.y * q.y + q.z * q.z)
    return det_atan2(siny, cosy)


# ==============================================================================
# 1. Bit-Packed `NetPodComponent` Codec for `CombatStateComponent`
# ==============================================================================

@fieldwise_init
struct CombatNetStatePod(NetPodComponent, Copyable, ImplicitlyCopyable, Movable):
    """Compact bit-packed (~16 B) network replica of `CombatStateComponent`."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.CombatNetStatePod")
    comptime STORAGE_MODE: Int = STORAGE_TABLE

    var hp: Float32
    var max_hp: Float32
    var poise: Float32
    var max_poise: Float32
    var iframe_ticks: Int
    var hitstop_ticks: Int
    var stagger_ticks: Int
    var attack_tick: Int
    var combo_step: Int
    var is_attacking: Bool
    var is_staggered: Bool
    var is_dead: Bool
    var team: Int
    var last_hit_attack_id: UInt32

    def __init__(out self):
        self.hp = 100.0
        self.max_hp = 100.0
        self.poise = 50.0
        self.max_poise = 50.0
        self.iframe_ticks = 0
        self.hitstop_ticks = 0
        self.stagger_ticks = 0
        self.attack_tick = 0
        self.combo_step = 0
        self.is_attacking = False
        self.is_staggered = False
        self.is_dead = False
        self.team = 0
        self.last_hit_attack_id = 0

    @staticmethod
    def from_combat_state(cs: CombatStateComponent) -> Self:
        return Self(
            hp=cs.hp,
            max_hp=cs.max_hp,
            poise=cs.poise,
            max_poise=cs.max_poise,
            iframe_ticks=cs.iframe_ticks,
            hitstop_ticks=cs.hitstop_ticks,
            stagger_ticks=cs.stagger_ticks,
            attack_tick=cs.attack_tick,
            combo_step=cs.combo_step,
            is_attacking=cs.is_attacking,
            is_staggered=cs.is_staggered,
            is_dead=cs.is_dead,
            team=cs.team,
            last_hit_attack_id=UInt32(cs.last_hit_attack_id & UInt64(0xFFFFFFFF)),
        )

    def apply_to_combat_state(self, mut cs: CombatStateComponent):
        cs.hp = max(Float32(0.0), _cn_fin(self.hp, cs.hp))
        cs.max_hp = max(Float32(1.0), _cn_fin(self.max_hp, cs.max_hp))
        cs.poise = max(Float32(0.0), _cn_fin(self.poise, cs.poise))
        cs.max_poise = max(Float32(1.0), _cn_fin(self.max_poise, cs.max_poise))
        cs.iframe_ticks = max(0, self.iframe_ticks)
        cs.hitstop_ticks = max(0, self.hitstop_ticks)
        cs.stagger_ticks = max(0, self.stagger_ticks)
        cs.attack_tick = max(0, self.attack_tick)
        cs.combo_step = max(0, self.combo_step)
        cs.is_attacking = self.is_attacking
        cs.is_staggered = self.is_staggered
        cs.is_dead = self.is_dead
        cs.team = self.team
        cs.last_hit_attack_id = UInt64(self.last_hit_attack_id)

    def net_encode(self, mut writer: BitWriter):
        # 128 bits = 16 bytes exact wire representation
        writer.write_bits(UInt64(max(0, min(65535, Int(_cn_clamp(self.hp, 0.0, 6553.5, 0.0) * Float32(10.0) + Float32(0.5))))), 16)
        writer.write_bits(UInt64(max(10, min(65535, Int(_cn_clamp(self.max_hp, 1.0, 6553.5, 100.0) * Float32(10.0) + Float32(0.5))))), 16)
        writer.write_bits(UInt64(max(0, min(4095, Int(_cn_clamp(self.poise, 0.0, 409.5, 0.0) * Float32(10.0) + Float32(0.5))))), 12)
        writer.write_bits(UInt64(max(10, min(4095, Int(_cn_clamp(self.max_poise, 1.0, 409.5, 50.0) * Float32(10.0) + Float32(0.5))))), 12)
        writer.write_bits(UInt64(max(0, min(255, self.iframe_ticks))), 8)
        writer.write_bits(UInt64(max(0, min(63, self.hitstop_ticks))), 6)
        writer.write_bits(UInt64(max(0, min(255, self.stagger_ticks))), 8)
        writer.write_bits(UInt64(max(0, min(255, self.attack_tick))), 8)
        writer.write_bits(UInt64(max(0, min(7, self.combo_step))), 3)
        writer.write_bool(self.is_attacking)
        writer.write_bool(self.is_staggered)
        writer.write_bool(self.is_dead)
        writer.write_bits(UInt64(max(0, min(15, self.team))), 4)
        writer.write_u32(self.last_hit_attack_id)

    @staticmethod
    def net_decode(mut reader: BitReader) -> Self:
        var out = Self()
        out.hp = Float32(reader.read_bits(16)) * Float32(0.1)
        out.max_hp = max(Float32(1.0), Float32(reader.read_bits(16)) * Float32(0.1))
        out.poise = Float32(reader.read_bits(12)) * Float32(0.1)
        out.max_poise = max(Float32(1.0), Float32(reader.read_bits(12)) * Float32(0.1))
        out.iframe_ticks = Int(reader.read_bits(8))
        out.hitstop_ticks = Int(reader.read_bits(6))
        out.stagger_ticks = Int(reader.read_bits(8))
        out.attack_tick = Int(reader.read_bits(8))
        out.combo_step = Int(reader.read_bits(3))
        out.is_attacking = reader.read_bool()
        out.is_staggered = reader.read_bool()
        out.is_dead = reader.read_bool()
        out.team = Int(reader.read_bits(4))
        out.last_hit_attack_id = reader.read_u32()
        return out


# ==============================================================================
# 2. Client-Side Predicted Melee Combo State & Reconciliation
# ==============================================================================

@fieldwise_init
struct PredictedComboInput(RollbackInput):
    """Quantized per-tick melee combat input for client prediction and server verification."""
    var move_x: Int8
    var move_z: Int8
    var yaw_i16: Int16
    var buttons: UInt8
    var attack_seq: UInt16

    def __init__(out self):
        self.move_x = 0
        self.move_z = 0
        self.yaw_i16 = 0
        self.buttons = 0
        self.attack_seq = 0

    @staticmethod
    def from_axes(
        mx: Float32,
        mz: Float32,
        yaw_rad: Float32,
        buttons: UInt8,
        attack_seq: UInt16 = 0,
    ) -> Self:
        var qx = Int8(max(-127, min(127, Int(_cn_clamp(mx, -1.0, 1.0, 0.0) * Float32(127.0)))))
        var qz = Int8(max(-127, min(127, Int(_cn_clamp(mz, -1.0, 1.0, 0.0) * Float32(127.0)))))
        var qy = Int16(max(-32767, min(32767, Int(_cn_clamp(yaw_rad, -3.1415926, 3.1415926, 0.0) * Float32(10000.0)))))
        return Self(qx, qz, qy, buttons, attack_seq)

    def yaw_rad(self) -> Float32:
        return Float32(self.yaw_i16) * Float32(0.0001)

    def encode_bits(self, mut writer: BitWriter):
        writer.write_u8(UInt8(Int(self.move_x) & 0xFF))
        writer.write_u8(UInt8(Int(self.move_z) & 0xFF))
        writer.write_u16(UInt16(Int(self.yaw_i16) & 0xFFFF))
        writer.write_u8(self.buttons)
        writer.write_u16(self.attack_seq)

    def decode_bits(mut self, mut reader: BitReader):
        var rx = Int(reader.read_u8())
        var rz = Int(reader.read_u8())
        var ry = Int(reader.read_u16())
        self.move_x = Int8(rx - 256 if rx >= 128 else rx)
        self.move_z = Int8(rz - 256 if rz >= 128 else rz)
        self.yaw_i16 = Int16(ry - 65536 if ry >= 32768 else ry)
        self.buttons = reader.read_u8()
        self.attack_seq = reader.read_u16()

    def same_input(self, other: Self) -> Bool:
        return (
            self.move_x == other.move_x
            and self.move_z == other.move_z
            and self.yaw_i16 == other.yaw_i16
            and self.buttons == other.buttons
            and self.attack_seq == other.attack_seq
        )


@always_inline
def pack_combo_state_flags(
    combo_step: Int,
    attack_tick: Int,
    iframe_ticks: Int,
    is_attacking: Bool,
    is_staggered: Bool,
    is_dead: Bool,
) -> UInt32:
    """Packs melee combo/iframe/stagger flags into `PredictedState.state_flags`."""
    var f = UInt32(max(0, min(7, combo_step)))
    f |= UInt32(max(0, min(255, attack_tick))) << 3
    f |= UInt32(max(0, min(63, iframe_ticks))) << 11
    if is_attacking:
        f |= UInt32(1 << 17)
    if is_staggered:
        f |= UInt32(1 << 18)
    if is_dead:
        f |= UInt32(1 << 19)
    return f


@always_inline
def unpack_combo_step(flags: UInt32) -> Int:
    return Int(flags & UInt32(7))


@always_inline
def unpack_attack_tick(flags: UInt32) -> Int:
    return Int((flags >> 3) & UInt32(255))


@always_inline
def unpack_iframe_ticks(flags: UInt32) -> Int:
    return Int((flags >> 11) & UInt32(63))


@always_inline
def unpack_is_attacking(flags: UInt32) -> Bool:
    return (flags & UInt32(1 << 17)) != 0


struct PredictedCombatStepper(PredictionStepper, Copyable, Movable):
    """Deterministic single-tick predicted melee combo & dodge stepper with swept world collision."""
    var move_speed: Float32
    var lunge_speed: Float32
    var dodge_speed: Float32
    var chain_tick: Int
    var recovery_tick: Int
    var max_combo: Int
    var dodge_iframe_ticks: Int
    var collision_world: PredictionCollisionWorld
    var collider_radius: Float32
    var collider_half_height: Float32

    def __init__(
        out self,
        move_speed: Float32 = 6.0,
        lunge_speed: Float32 = 3.5,
        dodge_speed: Float32 = 11.0,
        chain_tick: Int = 10,
        recovery_tick: Int = 18,
        max_combo: Int = 3,
        dodge_iframe_ticks: Int = 14,
        collider_radius: Float32 = 0.4,
        collider_half_height: Float32 = 0.9,
    ):
        self.move_speed = move_speed
        self.lunge_speed = lunge_speed
        self.dodge_speed = dodge_speed
        self.chain_tick = max(2, chain_tick)
        self.recovery_tick = max(self.chain_tick + 2, recovery_tick)
        self.max_combo = max(1, min(7, max_combo))
        self.dodge_iframe_ticks = max(2, min(60, dodge_iframe_ticks))
        self.collision_world = PredictionCollisionWorld()
        self.collider_radius = max(Float32(0.05), collider_radius)
        self.collider_half_height = max(Float32(0.0), collider_half_height)

    def add_wall_aabb(mut self, min_p: Vec3, max_p: Vec3):
        self.collision_world.add_box(min_p, max_p)

    def add_pillar_capsule(mut self, a: Vec3, b: Vec3, radius: Float32):
        self.collision_world.add_capsule(a, b, radius)

    def sync_static_colliders_from_physics(mut self, pw: PhysicsWorld) -> Int:
        return self.collision_world.sync_static_colliders_from_physics(pw)

    def step_combo(
        self,
        mut state: PredictedState,
        mut combat: CombatStateComponent,
        inp: PredictedComboInput,
        dt: Float32,
    ):
        """Steps kinematic + melee combo state deterministically for both client prediction and server authority."""
        var safe_dt = _cn_clamp(dt, 0.001, 0.1, Float32(1.0 / 60.0))
        step_combat_tick(combat, safe_dt)
        var yaw = inp.yaw_rad()
        state.rot = _yaw_to_quat(yaw)
        var fwd = Vec3(det_sin(yaw), Float32(0.0), det_cos(yaw))
        var mx = Float32(inp.move_x) * Float32(1.0 / 127.0)
        var mz = Float32(inp.move_z) * Float32(1.0 / 127.0)

        var pressed_dodge = (inp.buttons & COMBAT_BTN_DODGE) != 0
        var pressed_attack = ((inp.buttons & COMBAT_BTN_LIGHT) != 0) or ((inp.buttons & COMBAT_BTN_HEAVY) != 0)
        var pressed_block = (inp.buttons & COMBAT_BTN_BLOCK) != 0

        if not combat.is_dead and combat.hitstop_ticks == 0 and not combat.is_staggered:
            if pressed_dodge and combat.iframe_ticks == 0:
                combat.iframe_ticks = self.dodge_iframe_ticks
                combat.is_attacking = False
                combat.attack_tick = 0
                combat.combo_step = 0
                state.vel = Vec3(fwd.x * self.dodge_speed, Float32(0.0), fwd.z * self.dodge_speed)
            elif pressed_attack:
                if not combat.is_attacking:
                    combat.is_attacking = True
                    combat.attack_tick = 1
                    combat.combo_step = 1
                    state.vel = Vec3(fwd.x * self.lunge_speed, Float32(0.0), fwd.z * self.lunge_speed)
                elif combat.attack_tick >= self.chain_tick and combat.combo_step < self.max_combo:
                    combat.combo_step += 1
                    combat.attack_tick = 1
                    state.vel = Vec3(fwd.x * (self.lunge_speed * Float32(1.15)), Float32(0.0), fwd.z * (self.lunge_speed * Float32(1.15)))
            if combat.is_attacking:
                if combat.attack_tick >= self.recovery_tick:
                    combat.is_attacking = False
                    combat.attack_tick = 0
                    combat.combo_step = 0
                else:
                    # Slight forward momentum decay during swing
                    state.vel = Vec3(state.vel.x * Float32(0.86), Float32(0.0), state.vel.z * Float32(0.86))
            elif combat.iframe_ticks > 0:
                state.vel = Vec3(state.vel.x * Float32(0.90), Float32(0.0), state.vel.z * Float32(0.90))
            else:
                state.vel = Vec3(mx * self.move_speed, Float32(0.0), mz * self.move_speed)
        else:
            state.vel = Vec3(Float32(0.0), Float32(0.0), Float32(0.0))

        if self.collision_world.is_empty():
            state.pos = state.pos + state.vel * safe_dt
        else:
            var desired_v = state.vel
            _ = step_kinematic_colliding(
                state,
                desired_v,
                safe_dt,
                self.collision_world,
                radius=self.collider_radius,
                half_height=self.collider_half_height,
            )
        state.hp = combat.hp
        state.max_hp = combat.max_hp
        state.poise = combat.poise
        state.team = combat.team
        state.hitstop_ticks = combat.hitstop_ticks
        var stance = UInt32(0)
        if pressed_block and not combat.is_dead:
            stance |= UInt32(1 << 0)
        if combat.iframe_ticks > 0:
            stance |= UInt32(1 << 1)
        if combat.is_attacking:
            stance |= UInt32(1 << 2)
        state.stance_flags = stance
        state.state_flags = pack_combo_state_flags(
            combat.combo_step,
            combat.attack_tick,
            combat.iframe_ticks,
            combat.is_attacking,
            combat.is_staggered,
            combat.is_dead,
        )
        state.state_hash = state.compute_hash()

    def step_prediction(
        mut self,
        mut state: PredictedState,
        input_ptr: Int,
        input_seq: Int,
        tick: Int,
        dt: Float32,
    ):
        _ = input_seq
        _ = tick
        if input_ptr == 0:
            return
        var inp = Pointer[PredictedComboInput, ImmutAnyOrigin](unsafe_from_address=input_ptr)[unsafe_offset=0]
        var cs = CombatStateComponent(state.max_hp, max(Float32(1.0), state.poise), state.team)
        cs.hp = state.hp
        cs.poise = state.poise
        cs.hitstop_ticks = state.hitstop_ticks
        cs.combo_step = unpack_combo_step(state.state_flags)
        cs.attack_tick = unpack_attack_tick(state.state_flags)
        cs.iframe_ticks = unpack_iframe_ticks(state.state_flags)
        cs.is_attacking = unpack_is_attacking(state.state_flags)
        cs.is_staggered = (state.state_flags & UInt32(1 << 18)) != 0
        cs.is_dead = (state.state_flags & UInt32(1 << 19)) != 0
        self.step_combo(state, cs, inp, dt)


struct PredictedMeleeController(Movable):
    """High-level client-side melee prediction buffer + visual smoother + reconciliation."""
    var buffer: ClientPredictionBuffer[PredictedComboInput]
    var stepper: PredictedCombatStepper
    var smoother: VisualSmoother
    var current_state: PredictedState
    var current_combat: CombatStateComponent
    var next_seq: Int

    def __init__(out self, start_pos: Vec3 = Vec3(), team: Int = 0):
        self.buffer = ClientPredictionBuffer[PredictedComboInput](capacity=128)
        self.stepper = PredictedCombatStepper()
        self.smoother = VisualSmoother()
        self.current_state = PredictedState(pos=start_pos)
        self.current_combat = CombatStateComponent(100.0, 50.0, team)
        self.next_seq = 1

    def push_local_input(
        mut self,
        tick: Int,
        inp: PredictedComboInput,
        dt: Float32 = Float32(1.0 / 60.0),
    ) -> Tuple[Int, PredictedState]:
        """Predicts one local melee/movement tick with zero latency and buffers it for reconciliation."""
        var seq = self.next_seq
        self.next_seq += 1
        self.stepper.step_combo(self.current_state, self.current_combat, inp, dt)
        self.buffer.push_predicted(seq, inp, self.current_state, tick, dt)
        return (seq, self.current_state)

    def reconcile_authoritative(
        mut self,
        acked_seq: Int,
        auth_state: PredictedState,
        auth_combat: CombatStateComponent,
    ) -> PredictedState:
        """Reconciles against authoritative server combat state, replaying unacked inputs via `PredictedCombatStepper`."""
        var before_state = self.current_state
        var before_vis_pos = self.smoother.smooth_pos(before_state.pos)
        var before_vis_rot = self.smoother.smooth_rot(before_state.rot)
        var prev_mis = self.buffer.mispredictions
        var reconciled = self.buffer.reconcile_with[PredictedCombatStepper](acked_seq, auth_state, self.stepper)
        self.current_state = reconciled
        self.current_combat = auth_combat.copy()
        self.current_combat.hp = reconciled.hp
        self.current_combat.poise = reconciled.poise
        self.current_combat.team = reconciled.team
        self.current_combat.hitstop_ticks = reconciled.hitstop_ticks
        self.current_combat.combo_step = unpack_combo_step(reconciled.state_flags)
        self.current_combat.attack_tick = unpack_attack_tick(reconciled.state_flags)
        self.current_combat.iframe_ticks = unpack_iframe_ticks(reconciled.state_flags)
        self.current_combat.is_attacking = unpack_is_attacking(reconciled.state_flags)
        if self.buffer.mispredictions > prev_mis and (
            (before_state.pos - reconciled.pos).length_squared() > Float32(1.0e-8)
            or abs(
                before_state.rot.x * reconciled.rot.x
                + before_state.rot.y * reconciled.rot.y
                + before_state.rot.z * reconciled.rot.z
                + before_state.rot.w * reconciled.rot.w
            ) < Float32(0.99999)
        ):
            self.smoother.record_correction(
                before_vis_pos, reconciled.pos, before_vis_rot, reconciled.rot
            )
        return reconciled


# ==============================================================================
# 3. Multi-Part `HurtboxComponent` History Ring & Lag-Compensated Resolver
# ==============================================================================

@fieldwise_init
struct HurtboxZoneSpec(Copyable, Movable):
    """Single anatomical hurtbox zone (head, torso, limbs, weapon) backed by `HurtboxComponent`."""
    var zone_id: Int
    var shape: Int
    var half_height: Float32
    var hurtbox: HurtboxComponent

    def __init__(out self):
        self.zone_id = HURTBOX_ZONE_TORSO
        self.shape = HITBOX_SHAPE_SPHERE
        self.half_height = 0.0
        self.hurtbox = HurtboxComponent()


struct MultiPartHurtboxRig(Component, Copyable, Movable):
    """Multi-part anatomical `HurtboxComponent` collection for one combatant entity (usable directly as an ECS Component)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.MultiPartHurtboxRig")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE

    var entity_id: Int
    var zones: List[HurtboxZoneSpec]

    def __init__(out self, entity_id: Int = -1):
        self.entity_id = entity_id
        self.zones = List[HurtboxZoneSpec]()

    def __init__(out self, *, copy: Self):
        self.entity_id = copy.entity_id
        self.zones = copy.zones.copy()

    @staticmethod
    def humanoid_default(entity_id: Int) -> Self:
        """Builds a standard 4-part humanoid hurtbox rig: Head (2.0x), Torso (1.0x), Left/Right Limbs (0.75x)."""
        var rig = Self(entity_id)
        var head = HurtboxComponent(True, Vec3(0.0, 1.65, 0.0), 0.24, 2.0, 1.5)
        var torso = HurtboxComponent(True, Vec3(0.0, 1.05, 0.0), 0.38, 1.0, 1.0)
        var limb_l = HurtboxComponent(True, Vec3(-0.42, 0.95, 0.0), 0.22, 0.75, 0.7)
        var limb_r = HurtboxComponent(True, Vec3(0.42, 0.95, 0.0), 0.22, 0.75, 0.7)
        rig.zones.append(HurtboxZoneSpec(HURTBOX_ZONE_HEAD, HITBOX_SHAPE_SPHERE, 0.0, head^))
        rig.zones.append(HurtboxZoneSpec(HURTBOX_ZONE_TORSO, HITBOX_SHAPE_CAPSULE, 0.35, torso^))
        rig.zones.append(HurtboxZoneSpec(HURTBOX_ZONE_LIMB_L, HITBOX_SHAPE_SPHERE, 0.0, limb_l^))
        rig.zones.append(HurtboxZoneSpec(HURTBOX_ZONE_LIMB_R, HITBOX_SHAPE_SPHERE, 0.0, limb_r^))
        return rig^

    def emit_world_poses(
        self,
        world_pos: Vec3,
        world_rot: Quat,
        mut out_poses: List[HitboxPose],
    ):
        var q = world_rot.normalized()
        for i in range(len(self.zones)):
            ref z = self.zones[i]
            if not z.hurtbox.enabled:
                continue
            var world_c = world_pos + q.rotate(z.hurtbox.local_offset)
            if z.shape == HITBOX_SHAPE_CAPSULE:
                out_poses.append(
                    HitboxPose.capsule(
                        self.entity_id,
                        world_c,
                        q,
                        z.hurtbox.radius,
                        z.half_height,
                        z.zone_id,
                    )
                )
            else:
                out_poses.append(
                    HitboxPose.sphere(
                        self.entity_id,
                        world_c,
                        z.hurtbox.radius,
                        z.zone_id,
                    )
                )

    def find_zone(self, zone_id: Int) -> Tuple[Bool, HurtboxComponent]:
        for i in range(len(self.zones)):
            if self.zones[i].zone_id == zone_id:
                return (True, self.zones[i].hurtbox.copy())
        return (False, HurtboxComponent())


@fieldwise_init
struct CombatAttackIntent(Copyable, Movable):
    """Client-submitted melee swing or projectile ray attack intent with client-perceived server time."""
    var attacker_id: Int
    var attack_id: UInt64
    var client_view_time_ms: Float64
    var swing_center: Vec3
    var swing_radius: Float32
    var aim_origin: Vec3
    var aim_dir: Vec3
    var max_range: Float32
    var is_raycast: Bool
    var hitbox: HitboxComponent

    def __init__(out self):
        self.attacker_id = -1
        self.attack_id = 1
        self.client_view_time_ms = 0.0
        self.swing_center = Vec3()
        self.swing_radius = 0.65
        self.aim_origin = Vec3()
        self.aim_dir = Vec3(0.0, 0.0, 1.0)
        self.max_range = 3.0
        self.is_raycast = False
        self.hitbox = HitboxComponent()


@fieldwise_init
struct LagCompCombatResult(Copyable, ImplicitlyCopyable, Movable):
    """Result of server-authoritative lag-compensated multi-part hurtbox hit resolution."""
    var hit: Bool
    var zone_id: Int
    var rewind_time_ms: Float64
    var rewind_clamped: Bool
    var dodged_by_fairness: Bool
    var occluded_by_wall: Bool
    var damage_event: DamageEvent

    def __init__(out self):
        self.hit = False
        self.zone_id = -1
        self.rewind_time_ms = 0.0
        self.rewind_clamped = False
        self.dodged_by_fairness = False
        self.occluded_by_wall = False
        self.damage_event = DamageEvent()


struct ServerCombatLagCompResolver(Movable):
    """Server-authoritative lag-compensated multi-part `HurtboxComponent` hit resolver (up to 250 ms ping)
    with static level-geometry wall-occlusion verification."""
    var history: HitboxSnapshotRing
    var walls: StaticOcclusionWorld
    var max_rewind_ms: Float64
    var favor_defender_dodge_ms: Float64
    var latest_server_time_ms: Float64
    var total_queries: Int
    var total_hits: Int
    var total_clamped_rewinds: Int
    var total_dodge_arbitrations: Int
    var total_wall_occlusions: Int

    def __init__(
        out self,
        history_capacity: Int = 64,
        max_rewind_ms: Float64 = COMBAT_DEFAULT_MAX_REWIND_MS,
        favor_defender_dodge_ms: Float64 = COMBAT_DEFAULT_FAVOR_DODGE_MS,
    ):
        var cap = max(8, history_capacity)
        var max_rw = max(0.0, min(500.0, max_rewind_ms))
        self.history = HitboxSnapshotRing(capacity=cap, max_rewind_ms=max_rw)
        self.walls = StaticOcclusionWorld()
        self.max_rewind_ms = max_rw
        self.favor_defender_dodge_ms = max(0.0, min(150.0, favor_defender_dodge_ms))
        self.latest_server_time_ms = 0.0
        self.total_queries = 0
        self.total_hits = 0
        self.total_clamped_rewinds = 0
        self.total_dodge_arbitrations = 0
        self.total_wall_occlusions = 0

    def add_wall_aabb(mut self, min_p: Vec3, max_p: Vec3):
        """Registers a static level wall AABB checked during historical lag-compensated rewind."""
        self.walls.add_wall_aabb(min_p, max_p)

    def sync_static_colliders_from_physics(mut self, pw: PhysicsWorld) -> Int:
        """Synchronizes static occluder AABBs directly from `PhysicsWorld`."""
        return self.walls.sync_static_colliders_from_physics(pw)

    def record_frame_hurtboxes(
        mut self,
        tick: Int,
        server_time_ms: Float64,
        rigs: List[MultiPartHurtboxRig],
        world_positions: List[Vec3],
        world_rotations: List[Quat],
    ):
        """Records all multi-part `HurtboxComponent` zones for every actor at `(tick, server_time_ms)`."""
        var n = min(len(rigs), min(len(world_positions), len(world_rotations)))
        var poses = List[HitboxPose](capacity=n * 4)
        for i in range(n):
            rigs[i].emit_world_poses(world_positions[i], world_rotations[i], poses)
        self.history.record_snapshot(tick, server_time_ms, poses)
        self.latest_server_time_ms = server_time_ms

    def resolve_attack(
        mut self,
        intent: CombatAttackIntent,
        mut attacker_state: CombatStateComponent,
        defender_id: Int,
        defender_rig: MultiPartHurtboxRig,
        mut defender_state: CombatStateComponent,
        defender_dodge_start_ms: Float64 = -1.0e9,
    ) -> LagCompCombatResult:
        """Rewinds multi-part hurtboxes up to `max_rewind_ms` (250 ms), picks highest-value hit zone,
        enforces dodge fairness arbitrage, and delegates damage to `evaluate_combat_hit()`."""
        self.total_queries += 1
        var res = LagCompCombatResult()

        # Defender dodge fairness arbitrage: if defender initiated i-frames recently within window
        if (
            defender_state.iframe_ticks > 0
            and (self.latest_server_time_ms - defender_dodge_start_ms) <= self.favor_defender_dodge_ms
        ):
            res.dodged_by_fairness = True
            self.total_dodge_arbitrations += 1
            return res

        var best_hit = LagCompHit()
        var best_mult = Float32(-1.0)
        var best_hurtbox = HurtboxComponent()
        var found = False

        if intent.is_raycast:
            var rh = self.history.rewind_and_raycast_occluded(
                intent.client_view_time_ms,
                intent.aim_origin,
                intent.aim_dir,
                intent.max_range,
                self.walls,
                intent.attacker_id,
            )
            if rh.was_clamped:
                self.total_clamped_rewinds += 1
            if rh.occluded:
                res.occluded_by_wall = True
                res.rewind_time_ms = rh.rewind_time_ms
                res.rewind_clamped = rh.was_clamped
                self.total_wall_occlusions += 1
                return res
            if rh.hit and rh.entity_id == defender_id:
                var z = defender_rig.find_zone(rh.hitbox_id)
                if z[0]:
                    best_hit = rh
                    best_hurtbox = z[1].copy()
                    found = True
        else:
            var overlaps = self.history.rewind_and_overlap(
                intent.client_view_time_ms,
                intent.swing_center,
                intent.swing_radius,
                intent.attacker_id,
            )
            var saw_clamped = False
            var saw_occluded = False
            for i in range(len(overlaps)):
                var ov = overlaps[i]
                if ov.was_clamped:
                    saw_clamped = True
                if ov.entity_id != defender_id:
                    continue
                if self.walls.is_segment_occluded(intent.aim_origin, ov.point):
                    saw_occluded = True
                    continue
                var z = defender_rig.find_zone(ov.hitbox_id)
                if not z[0]:
                    continue
                # Prefer highest damage_multiplier zone (e.g. Head 2.0x > Torso 1.0x > Limb 0.75x)
                if z[1].damage_multiplier > best_mult:
                    best_mult = z[1].damage_multiplier
                    best_hit = ov
                    best_hurtbox = z[1].copy()
                    found = True
            if saw_clamped:
                self.total_clamped_rewinds += 1
            if not found and saw_occluded:
                res.occluded_by_wall = True
                self.total_wall_occlusions += 1
                return res

        if not found:
            return res

        res.rewind_time_ms = best_hit.rewind_time_ms
        res.rewind_clamped = best_hit.was_clamped
        res.zone_id = best_hit.hitbox_id

        # Construct active hitbox placed at the rewound contact point for bit-exact `evaluate_combat_hit`
        var active_hb = intent.hitbox.copy()
        active_hb.active = True
        active_hb.attack_id = intent.attack_id
        var is_crit = best_hit.hitbox_id == HURTBOX_ZONE_HEAD
        var hit_eval = evaluate_combat_hit(
            active_hb,
            best_hit.point,
            attacker_state,
            best_hurtbox,
            best_hit.point,
            defender_state,
            intent.attacker_id,
            defender_id,
            is_crit=is_crit,
        )
        if hit_eval[0]:
            res.hit = True
            res.damage_event = hit_eval[1]
            self.total_hits += 1
        return res


# ==============================================================================
# 4. Automatic `.flrp` V4 `#ghost=` Killcam Clip Recorder
# ==============================================================================

@fieldwise_init
struct _KillcamRingSample(Copyable, ImplicitlyCopyable, Movable):
    var valid: Bool
    var time_sec: Float32
    var pos: Vec3
    var yaw: Float32

    def __init__(out self):
        self.valid = False
        self.time_sec = 0.0
        self.pos = Vec3()
        self.yaw = 0.0


struct _KillcamActorTrack(Copyable, Movable):
    var entity_id: Int
    var name: String
    var samples: List[_KillcamRingSample]
    var head: Int
    var count: Int

    def __init__(out self, entity_id: Int = -1, name: String = "actor"):
        self.entity_id = entity_id
        self.name = name
        self.samples = List[_KillcamRingSample](length=COMBAT_KILLCAM_RING_CAP, fill=_KillcamRingSample())
        self.head = 0
        self.count = 0

    def push(mut self, time_sec: Float32, pos: Vec3, yaw: Float32):
        var slot = (self.head + self.count) % COMBAT_KILLCAM_RING_CAP
        if self.count == COMBAT_KILLCAM_RING_CAP:
            slot = self.head
            self.head = (self.head + 1) % COMBAT_KILLCAM_RING_CAP
        else:
            self.count += 1
        self.samples[slot] = _KillcamRingSample(True, time_sec, pos, yaw)

    def extract_window(self, min_time_sec: Float32, fps: Int, seed: UInt32) -> GhostTrack:
        var tr = GhostTrack(self.name, fps, seed)
        var t0 = Float32(-1.0)
        for i in range(self.count):
            var slot = (self.head + i) % COMBAT_KILLCAM_RING_CAP
            var s = self.samples[slot]
            if not s.valid or s.time_sec < min_time_sec:
                continue
            if t0 < Float32(0.0):
                t0 = s.time_sec
            tr.record(s.time_sec - t0, s.pos, s.yaw)
        return tr^


@fieldwise_init
struct KillcamClipExport(Copyable, Movable):
    """Exported `.flrp` V4 killcam binary + `#ghost=` URL hash triggered on combat kill."""
    var attacker_id: Int
    var victim_id: Int
    var kill_time_sec: Float32
    var flrp_v4_bytes: List[UInt8]
    var ghost_hash: String
    var track_count: Int

    def __init__(out self):
        self.attacker_id = -1
        self.victim_id = -1
        self.kill_time_sec = 0.0
        self.flrp_v4_bytes = List[UInt8]()
        self.ghost_hash = String()
        self.track_count = 0


struct KillcamRecorder(Movable):
    """Rolling ring-buffer combat pose recorder that exports `.flrp` V4 `#ghost=` killcams on kills."""
    var fps: Int
    var clip_duration_sec: Float32
    var seed: UInt32
    var tracks: List[_KillcamActorTrack]
    var exported_clips: List[KillcamClipExport]

    def __init__(out self, fps: Int = 20, clip_duration_sec: Float32 = 4.0, seed: UInt32 = 42):
        self.fps = max(5, min(60, fps))
        self.clip_duration_sec = max(Float32(0.5), min(Float32(15.0), clip_duration_sec))
        self.seed = seed
        self.tracks = List[_KillcamActorTrack]()
        self.exported_clips = List[KillcamClipExport]()

    def _find_or_add(mut self, entity_id: Int, name: String) -> Int:
        for i in range(len(self.tracks)):
            if self.tracks[i].entity_id == entity_id:
                return i
        var idx = len(self.tracks)
        self.tracks.append(_KillcamActorTrack(entity_id, name))
        return idx

    def record_pose(mut self, entity_id: Int, name: String, time_sec: Float32, pos: Vec3, yaw: Float32):
        var idx = self._find_or_add(entity_id, name)
        self.tracks[idx].push(time_sec, pos, yaw)

    def export_killcam(
        mut self,
        attacker_id: Int,
        victim_id: Int,
        kill_time_sec: Float32,
    ) raises -> KillcamClipExport:
        """Slices the last `clip_duration_sec` of attacker & victim poses into `.flrp` V4 + `#ghost=`."""
        var min_t = max(Float32(0.0), kill_time_sec - self.clip_duration_sec)
        var out_tracks = List[GhostTrack]()
        for i in range(len(self.tracks)):
            var eid = self.tracks[i].entity_id
            if eid == attacker_id or eid == victim_id:
                var tr = self.tracks[i].extract_window(min_t, self.fps, self.seed)
                if len(tr.samples) > 0:
                    out_tracks.append(tr^)
        var flrp = encode_flrp_ghost_v4(out_tracks, quantized=True, max_bytes=MAX_GHOST_URL_BYTES)
        var gh = encode_ghost_hash(flrp, max_bytes=MAX_GHOST_URL_BYTES)
        var clip = KillcamClipExport(
            attacker_id=attacker_id,
            victim_id=victim_id,
            kill_time_sec=kill_time_sec,
            flrp_v4_bytes=flrp.copy(),
            ghost_hash=gh,
            track_count=len(out_tracks),
        )
        self.exported_clips.append(clip.copy())
        return clip^

    def on_damage_event(mut self, ev: DamageEvent, current_time_sec: Float32) raises -> Bool:
        """Automatically exports a `.flrp` V4 `#ghost=` killcam whenever `ev.caused_kill` is true."""
        if not ev.caused_kill:
            return False
        _ = self.export_killcam(ev.attacker_id, ev.defender_id, current_time_sec)
        return True


# ==============================================================================
# 5. `CombatNetResource` & `CombatNetPlugin` (`EnginePlugin`)
# ==============================================================================

struct CombatNetResource(Resource, Movable):
    """ECS Resource hosting `ServerCombatLagCompResolver`, cached per-entity `MultiPartHurtboxRig`s,
    auto-synced `StaticOcclusionWorld`, and automatic `KillcamRecorder`."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.CombatNetResource")

    var resolver: ServerCombatLagCompResolver
    var killcam: KillcamRecorder
    var cached_rigs: Dict[Int, MultiPartHurtboxRig]
    var last_static_body_sig: UInt64
    var has_static_body_sync: Bool
    var static_occlusion_syncs: Int
    var rig_cache_hits: Int
    var rig_cache_misses: Int
    var sim_tick: Int
    var sim_time_sec: Float64

    def __init__(
        out self,
        max_rewind_ms: Float64 = COMBAT_DEFAULT_MAX_REWIND_MS,
        killcam_fps: Int = 20,
    ):
        self.resolver = ServerCombatLagCompResolver(
            history_capacity=64,
            max_rewind_ms=max_rewind_ms,
        )
        self.killcam = KillcamRecorder(fps=killcam_fps, clip_duration_sec=4.0, seed=1337)
        self.cached_rigs = Dict[Int, MultiPartHurtboxRig]()
        self.last_static_body_sig = UInt64(0)
        self.has_static_body_sync = False
        self.static_occlusion_syncs = 0
        self.rig_cache_hits = 0
        self.rig_cache_misses = 0
        self.sim_tick = 0
        self.sim_time_sec = 0.0

    def set_entity_rig(mut self, entity_id: Int, rig: MultiPartHurtboxRig):
        var copy_rig = rig.copy()
        copy_rig.entity_id = entity_id
        self.cached_rigs[entity_id] = copy_rig^


struct QueuedCombatAttackIntent(Copyable, Movable):
    """Queued server-authoritative attack intent with optional target defender ID and dodge timestamp."""
    var intent: CombatAttackIntent
    var target_defender_id: Int
    var defender_dodge_start_ms: Float64

    def __init__(
        out self,
        intent: CombatAttackIntent = CombatAttackIntent(),
        target_defender_id: Int = -1,
        defender_dodge_start_ms: Float64 = -1.0e9,
    ):
        self.intent = intent.copy()
        self.target_defender_id = target_defender_id
        self.defender_dodge_start_ms = defender_dodge_start_ms


struct CombatAttackIntentComponent(Component, Copyable, Movable):
    """ECS Component holding a pending `CombatAttackIntent` dispatched automatically by `CombatNetPlugin` (`#092`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.net.CombatAttackIntentComponent")
    comptime STORAGE_MODE: Int = STORAGE_SPARSE

    var intent: CombatAttackIntent
    var target_defender_id: Int
    var defender_dodge_start_ms: Float64
    var pending: Bool

    def __init__(
        out self,
        intent: CombatAttackIntent = CombatAttackIntent(),
        target_defender_id: Int = -1,
        defender_dodge_start_ms: Float64 = -1.0e9,
        pending: Bool = True,
    ):
        self.intent = intent.copy()
        self.target_defender_id = target_defender_id
        self.defender_dodge_start_ms = defender_dodge_start_ms
        self.pending = pending

    def __init__(out self, *, copy: Self):
        self.intent = copy.intent.copy()
        self.target_defender_id = copy.target_defender_id
        self.defender_dodge_start_ms = copy.defender_dodge_start_ms
        self.pending = copy.pending


struct CombatAttackIntentQueueResource(Resource, Movable):
    """ECS queue Resource feeding `CombatAttackIntent`s directly into `_sys_combat_net_resolve` (`#092`)."""
    comptime RESOURCE_ID: UInt64 = comp_hash64("flint.net.CombatAttackIntentQueueResource")

    var pending: List[QueuedCombatAttackIntent]
    var resolved_results: List[LagCompCombatResult]
    var total_intents_processed: Int
    var total_hits_resolved: Int
    var total_killcams_triggered: Int

    def __init__(out self):
        self.pending = List[QueuedCombatAttackIntent]()
        self.resolved_results = List[LagCompCombatResult]()
        self.total_intents_processed = 0
        self.total_hits_resolved = 0
        self.total_killcams_triggered = 0

    def enqueue(
        mut self,
        intent: CombatAttackIntent,
        target_defender_id: Int = -1,
        defender_dodge_start_ms: Float64 = -1.0e9,
    ):
        self.pending.append(
            QueuedCombatAttackIntent(intent, target_defender_id, defender_dodge_start_ms)
        )

    def drain_results(mut self) -> List[LagCompCombatResult]:
        var out = self.resolved_results^
        self.resolved_results = List[LagCompCombatResult]()
        return out^


def _compute_static_physics_signature(pw: PhysicsWorld) -> UInt64:
    var h = UInt64(0x51A71C0CC1050001)
    var static_cnt = 0
    for i in range(len(pw.bodies)):
        ref b = pw.bodies[i]
        if not b.active or (not b.is_static and b.motion_mode != BODY_MOTION_STATIC):
            continue
        static_cnt += 1
        h = mix64(h ^ UInt64(i) ^ (UInt64(b.shape) << 32))
        h = mix64(h ^ UInt64(f32_bits(b.pos.x)) ^ (UInt64(f32_bits(b.pos.y)) << 32))
        h = mix64(h ^ UInt64(f32_bits(b.pos.z)) ^ (UInt64(f32_bits(b.radius)) << 32))
        h = mix64(h ^ UInt64(f32_bits(b.half_extents.x)) ^ (UInt64(f32_bits(b.half_extents.y)) << 32))
        h = mix64(h ^ UInt64(f32_bits(b.half_extents.z)) ^ (UInt64(f32_bits(b.half_height)) << 32))
        h = mix64(h ^ UInt64(f32_bits(b.rot.x)) ^ (UInt64(f32_bits(b.rot.w)) << 32))
    return mix64(h ^ UInt64(static_cnt))


def _sys_combat_net_record(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Fixed-step system auto-syncing `StaticOcclusionWorld` from `PhysicsWorld` on static-body changes,
    recording live ECS `HurtboxComponent` + cached `MultiPartHurtboxRig` poses into
    `ServerCombatLagCompResolver`, and sampling combatant transforms into `KillcamRecorder`."""
    ref world = world_ptr[unsafe_offset=0]
    ref res = res_ptr[unsafe_offset=0]
    var cnr_opt = res.get_ptr_mut[CombatNetResource]()
    if not cnr_opt:
        return
    ref cnr = cnr_opt.value()[unsafe_offset=0]
    var dt = Float64(1.0 / 60.0)
    var ft_opt = res.get_ptr[FixedTime]()
    if ft_opt:
        dt = Float64(ft_opt.value()[unsafe_offset=0].dt)
    cnr.sim_tick += 1
    cnr.sim_time_sec += dt

    # Auto-sync StaticOcclusionWorld whenever static bodies in PhysicsWorld change
    var pw_opt = res.get_ptr[PhysicsWorld]()
    if pw_opt:
        ref pw = pw_opt.value()[unsafe_offset=0]
        var sig = _compute_static_physics_signature(pw)
        if not cnr.has_static_body_sync or sig != cnr.last_static_body_sig:
            _ = cnr.resolver.sync_static_colliders_from_physics(pw)
            cnr.last_static_body_sig = sig
            cnr.has_static_body_sync = True
            cnr.static_occlusion_syncs += 1

    var b_hurt = world.bit_for[HurtboxComponent]()
    var b_rig = world.bit_for[MultiPartHurtboxRig]()
    var hurt_entities = world.query_entities(b_hurt)
    var rig_entities = world.query_entities(b_rig)
    var seen_ents = Dict[UInt64, Bool]()
    var entities = List[Entity](capacity=len(hurt_entities) + len(rig_entities))
    for i in range(len(hurt_entities)):
        var bits = hurt_entities[i].to_bits()
        if not seen_ents.get(bits, False):
            seen_ents[bits] = True
            entities.append(hurt_entities[i])
    for i in range(len(rig_entities)):
        var bits = rig_entities[i].to_bits()
        if not seen_ents.get(bits, False):
            seen_ents[bits] = True
            entities.append(rig_entities[i])

    var poses = List[HitboxPose](capacity=len(entities) * 4)
    for i in range(len(entities)):
        var e = entities[i]
        var rig_comp_opt = world.get_ptr[MultiPartHurtboxRig](e)
        var hb_opt = world.get_ptr[HurtboxComponent](e)
        if not rig_comp_opt:
            if not hb_opt or not hb_opt.value()[unsafe_offset=0].enabled:
                continue
        var pos = Vec3()
        var rot = Quat.identity()
        var gt_opt = world.get_ptr[GlobalTransform](e)
        if gt_opt:
            pos = gt_opt.value()[unsafe_offset=0].translation
            rot = gt_opt.value()[unsafe_offset=0].rotation
        else:
            var lt_opt = world.get_ptr[LocalTransform](e)
            if lt_opt:
                pos = lt_opt.value()[unsafe_offset=0].translation
                rot = lt_opt.value()[unsafe_offset=0].rotation
        var eid = Int(e.index)
        if rig_comp_opt:
            rig_comp_opt.value()[unsafe_offset=0].emit_world_poses(pos, rot, poses)
            cnr.rig_cache_hits += 1
        else:
            var cached_opt = cnr.cached_rigs.get(eid)
            if cached_opt:
                cached_opt.value().emit_world_poses(pos, rot, poses)
                cnr.rig_cache_hits += 1
            else:
                var rig = MultiPartHurtboxRig.humanoid_default(eid)
                rig.emit_world_poses(pos, rot, poses)
                cnr.cached_rigs[eid] = rig^
                cnr.rig_cache_misses += 1
        if cnr.sim_tick % 3 == 0:
            cnr.killcam.record_pose(
                eid,
                "actor_" + String(eid),
                Float32(cnr.sim_time_sec),
                pos,
                _quat_to_yaw(rot),
            )

    cnr.resolver.history.record_snapshot(cnr.sim_tick, cnr.sim_time_sec * 1000.0, poses)
    cnr.resolver.latest_server_time_ms = cnr.sim_time_sec * 1000.0


def _combat_entity_pose(world: World, e: Entity) -> Tuple[Vec3, Float32]:
    var gt_opt = world.get_ptr[GlobalTransform](e)
    if gt_opt:
        return (
            gt_opt.value()[unsafe_offset=0].translation,
            _quat_to_yaw(gt_opt.value()[unsafe_offset=0].rotation),
        )
    var lt_opt = world.get_ptr[LocalTransform](e)
    if lt_opt:
        return (
            lt_opt.value()[unsafe_offset=0].translation,
            _quat_to_yaw(lt_opt.value()[unsafe_offset=0].rotation),
        )
    return (Vec3(), Float32(0.0))


def _sys_combat_net_resolve(
    world_ptr: Pointer[World, MutAnyOrigin],
    res_ptr: Pointer[Resources, MutAnyOrigin],
    _pool_ptr: Pointer[JobPool, MutAnyOrigin],
    _cmds_ptr: Pointer[ParallelCommands, MutAnyOrigin],
    _ctx: Int,
):
    """Fixed-step system automatically resolving queued `CombatAttackIntentQueueResource` and
    `CombatAttackIntentComponent` attacks via `ServerCombatLagCompResolver.resolve_attack` and
    forwarding lethal hits into `KillcamRecorder.on_damage_event` (`#092`)."""
    ref world = world_ptr[unsafe_offset=0]
    ref res = res_ptr[unsafe_offset=0]
    var cnr_opt = res.get_ptr_mut[CombatNetResource]()
    var q_opt = res.get_ptr_mut[CombatAttackIntentQueueResource]()
    if not cnr_opt or not q_opt:
        return
    ref cnr = cnr_opt.value()[unsafe_offset=0]
    ref queue = q_opt.value()[unsafe_offset=0]

    var batch = List[QueuedCombatAttackIntent]()
    if len(queue.pending) > 0:
        for i in range(len(queue.pending)):
            batch.append(queue.pending[i].copy())
        queue.pending.clear()

    var b_intent = world.bit_for[CombatAttackIntentComponent]()
    var intent_ents = world.query_entities(b_intent)
    for i in range(len(intent_ents)):
        var ic_opt = world.get_ptr_mut[CombatAttackIntentComponent](intent_ents[i])
        if ic_opt and ic_opt.value()[unsafe_offset=0].pending:
            ref ic = ic_opt.value()[unsafe_offset=0]
            var copy_intent = ic.intent.copy()
            if copy_intent.attacker_id < 0:
                copy_intent.attacker_id = Int(intent_ents[i].index)
            batch.append(
                QueuedCombatAttackIntent(
                    copy_intent, ic.target_defender_id, ic.defender_dodge_start_ms
                )
            )
            ic.pending = False

    if len(batch) == 0:
        return

    var b_cs = world.bit_for[CombatStateComponent]()
    var combat_ents = world.query_entities(b_cs)
    var eid_to_ent = Dict[Int, Entity]()
    for i in range(len(combat_ents)):
        eid_to_ent[Int(combat_ents[i].index)] = combat_ents[i]

    var now_sec = Float32(cnr.sim_time_sec)
    for bi in range(len(batch)):
        ref req = batch[bi]
        queue.total_intents_processed += 1
        var att_e_opt = eid_to_ent.get(req.intent.attacker_id)
        var has_att_e = Bool(att_e_opt) and world.is_alive(att_e_opt.value())
        var dummy_att = CombatStateComponent()

        var candidate_defs = List[Entity]()
        if req.target_defender_id >= 0:
            var de_opt = eid_to_ent.get(req.target_defender_id)
            if de_opt and world.is_alive(de_opt.value()):
                candidate_defs.append(de_opt.value())
        else:
            for ci in range(len(combat_ents)):
                var ce = combat_ents[ci]
                if Int(ce.index) != req.intent.attacker_id and world.is_alive(ce):
                    candidate_defs.append(ce)

        for di in range(len(candidate_defs)):
            var def_e = candidate_defs[di]
            var def_id = Int(def_e.index)
            if def_id == req.intent.attacker_id:
                continue
            var def_cs_opt = world.get_ptr_mut[CombatStateComponent](def_e)
            if not def_cs_opt:
                continue
            var rig_opt = world.get_ptr[MultiPartHurtboxRig](def_e)
            var def_rig: MultiPartHurtboxRig
            if rig_opt:
                def_rig = rig_opt.value()[unsafe_offset=0].copy()
                def_rig.entity_id = def_id
            else:
                var cached_opt = cnr.cached_rigs.get(def_id)
                if cached_opt:
                    def_rig = cached_opt.value().copy()
                else:
                    def_rig = MultiPartHurtboxRig.humanoid_default(def_id)
                    cnr.cached_rigs[def_id] = def_rig.copy()

            var result: LagCompCombatResult
            if has_att_e:
                var att_cs_opt = world.get_ptr_mut[CombatStateComponent](att_e_opt.value())
                if att_cs_opt:
                    result = cnr.resolver.resolve_attack(
                        req.intent,
                        att_cs_opt.value()[unsafe_offset=0],
                        def_id,
                        def_rig,
                        def_cs_opt.value()[unsafe_offset=0],
                        req.defender_dodge_start_ms,
                    )
                else:
                    result = cnr.resolver.resolve_attack(
                        req.intent,
                        dummy_att,
                        def_id,
                        def_rig,
                        def_cs_opt.value()[unsafe_offset=0],
                        req.defender_dodge_start_ms,
                    )
            else:
                result = cnr.resolver.resolve_attack(
                    req.intent,
                    dummy_att,
                    def_id,
                    def_rig,
                    def_cs_opt.value()[unsafe_offset=0],
                    req.defender_dodge_start_ms,
                )

            if result.hit:
                queue.total_hits_resolved += 1
                queue.resolved_results.append(result)
                if result.damage_event.caused_kill:
                    # Capture exact lethal-frame poses so killcam export is always populated even on tick 1
                    if has_att_e:
                        var ap = _combat_entity_pose(world, att_e_opt.value())
                        cnr.killcam.record_pose(
                            req.intent.attacker_id,
                            "actor_" + String(req.intent.attacker_id),
                            now_sec,
                            ap[0],
                            ap[1],
                        )
                    var dp = _combat_entity_pose(world, def_e)
                    cnr.killcam.record_pose(
                        def_id, "actor_" + String(def_id), now_sec, dp[0], dp[1]
                    )
                try:
                    if cnr.killcam.on_damage_event(result.damage_event, now_sec):
                        queue.total_killcams_triggered += 1
                except:
                    pass
            elif req.target_defender_id >= 0 or result.occluded_by_wall or result.dodged_by_fairness:
                queue.resolved_results.append(result)


struct CombatNetPlugin(EnginePlugin, Copyable, Movable):
    """Registers `CombatNetResource`, `CombatAttackIntentQueueResource`, `MultiPartHurtboxRig`,
    `CombatAttackIntentComponent`, and fixed-step hurtbox recording + lag-compensated attack resolution (`#092`)."""
    var max_rewind_ms: Float64
    var killcam_fps: Int

    def __init__(
        out self,
        max_rewind_ms: Float64 = COMBAT_DEFAULT_MAX_REWIND_MS,
        killcam_fps: Int = 20,
    ):
        self.max_rewind_ms = max_rewind_ms
        self.killcam_fps = killcam_fps

    def name(self) -> String:
        return "CombatNetPlugin"

    def build(self, mut app: EngineApp):
        _ = app.world.register_component[CombatStateComponent]()
        _ = app.world.register_component[HurtboxComponent]()
        _ = app.world.register_component[MultiPartHurtboxRig]()
        _ = app.world.register_component[CombatAttackIntentComponent]()
        if not app.resources.has[CombatNetResource]():
            app.insert_resource[CombatNetResource](
                CombatNetResource(self.max_rewind_ms, self.killcam_fps)
            )
        if not app.resources.has[CombatAttackIntentQueueResource]():
            app.insert_resource[CombatAttackIntentQueueResource](
                CombatAttackIntentQueueResource()
            )
        var b_cs = app.world.bit_for[CombatStateComponent]()
        var b_hurt = app.world.bit_for[HurtboxComponent]()
        var b_rig = app.world.bit_for[MultiPartHurtboxRig]()
        var b_intent = app.world.bit_for[CombatAttackIntentComponent]()
        var b_gt = app.world.bit_for[GlobalTransform]()
        var b_lt = app.world.bit_for[LocalTransform]()
        var r_reads = List[UInt64]()
        r_reads.append(FixedTime.RESOURCE_ID)
        r_reads.append(PhysicsWorld.RESOURCE_ID)
        var r_writes = List[UInt64]()
        r_writes.append(CombatNetResource.RESOURCE_ID)
        var rec_id = app.add_system(
            STAGE_FIXED_UPDATE,
            "combat_net_record",
            _sys_combat_net_record,
            reads=b_hurt.union(b_rig).union(b_gt).union(b_lt),
            res_reads=r_reads,
            res_writes=r_writes,
        )
        var res_r_reads = List[UInt64]()
        res_r_reads.append(FixedTime.RESOURCE_ID)
        var res_r_writes = List[UInt64]()
        res_r_writes.append(CombatNetResource.RESOURCE_ID)
        res_r_writes.append(CombatAttackIntentQueueResource.RESOURCE_ID)
        _ = app.add_system(
            STAGE_FIXED_UPDATE,
            "combat_net_resolve",
            _sys_combat_net_resolve,
            reads=b_hurt.union(b_rig).union(b_gt).union(b_lt),
            writes=b_cs.union(b_intent),
            res_reads=res_r_reads,
            res_writes=res_r_writes,
            after_system_id=rec_id,
        )
