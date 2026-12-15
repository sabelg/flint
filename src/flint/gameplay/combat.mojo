"""Rollback-Deterministic Commercial Combat System (`flint.gameplay.combat`).

Provides `ComponentRegistry`-serializable, deterministic fixed-tick combat state:
  - `DamageTable`: per-damage-type resistance multipliers + crit/poise scaling
  - `CombatStateComponent`: HP, poise/stagger, i-frames, hit-stop freeze frames,
    attack/combo cursor, team affiliation, duplicate-swing guard (`last_hit_attack_id`)
  - `HitboxComponent`: active/chain frame windows directly syncable from `CombatTiming`
  - `HurtboxComponent`: local-space hurt volume with damage & poise multipliers
  - `DamageEvent` & `CombatResolver`: deterministic tick stepping and hit resolution.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sqrt
from flint.core.math import Vec3
from flint.ecs.world import Component, STORAGE_TABLE, comp_hash64
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.scene.transform_hierarchy import SerializableComponent
from flint.assets.json import JsonDocument
from flint.anim.combat_timing import CombatTiming

comptime DMG_PHYSICAL: Int = 0
comptime DMG_FIRE: Int = 1
comptime DMG_ICE: Int = 2
comptime DMG_LIGHTNING: Int = 3
comptime DMG_TRUE: Int = 4
comptime DMG_TYPE_COUNT: Int = 5
comptime MAX_DAMAGE_EVENTS: Int = 256
comptime COMBAT_HIT_DEDUP_SLOTS: Int = 8


@always_inline
def _fin_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _f32_str(v: Float32) -> String:
    return String(Float64(v)) if isfinite(v) else String("0.0")


def _closest_points_segments(
    a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3
) -> Tuple[Float32, Vec3, Vec3]:
    """Exact closest points between 3D segments `[a0, a1]` and `[b0, b1]` for swept-capsule /
    blade-segment anti-tunneling (`#095`). Returns `(dist_sq, closest_on_a, closest_on_b)`."""
    comptime EPS: Float32 = Float32(1.0e-7)
    var d1 = a1 - a0
    var d2 = b1 - b0
    var r = a0 - b0
    var a = d1.dot(d1)
    var e = d2.dot(d2)
    var f = d2.dot(r)
    var s = Float32(0.0)
    var t = Float32(0.0)
    if a <= EPS and e <= EPS:
        var diff0 = a0 - b0
        return (diff0.dot(diff0), a0, b0)
    if a <= EPS:
        t = max(Float32(0.0), min(Float32(1.0), f / e))
    else:
        var c = d1.dot(r)
        if e <= EPS:
            s = max(Float32(0.0), min(Float32(1.0), -c / a))
        else:
            var b = d1.dot(d2)
            var denom = a * e - b * b
            if denom > EPS:
                s = max(Float32(0.0), min(Float32(1.0), (b * f - c * e) / denom))
            else:
                s = Float32(0.0)
            t = (b * s + f) / e
            if t < Float32(0.0):
                t = Float32(0.0)
                s = max(Float32(0.0), min(Float32(1.0), -c / a))
            elif t > Float32(1.0):
                t = Float32(1.0)
                s = max(Float32(0.0), min(Float32(1.0), (b - c) / a))
    var pa = a0 + d1 * s
    var pb = b0 + d2 * t
    var diff = pa - pb
    return (diff.dot(diff), pa, pb)


@fieldwise_init
struct DamageTable(Copyable, ImplicitlyCopyable, Movable):
    """Per-damage-type resistance multipliers and critical-hit scaling."""
    var multipliers: SIMD[DType.float32, 8]
    var crit_multiplier: Float32
    var poise_resistance: Float32

    def __init__(out self):
        self.multipliers = SIMD[DType.float32, 8](1.0)
        self.crit_multiplier = 1.5
        self.poise_resistance = 1.0

    def set_multiplier(mut self, dmg_type: Int, mult: Float32):
        if dmg_type >= 0 and dmg_type < DMG_TYPE_COUNT:
            self.multipliers[dmg_type] = max(Float32(0.0), min(Float32(10.0), _fin_f32(mult, 1.0)))

    def compute_damage(self, base_damage: Float32, dmg_type: Int, is_crit: Bool = False) -> Float32:
        var base = max(Float32(0.0), _fin_f32(base_damage, 0.0))
        if dmg_type == DMG_TRUE:
            return base * (self.crit_multiplier if is_crit else Float32(1.0))
        var dt = max(0, min(DMG_TYPE_COUNT - 1, dmg_type))
        var m = self.multipliers[dt]
        var crit = self.crit_multiplier if is_crit else Float32(1.0)
        return max(Float32(0.0), base * m * crit)

    def write_bin(self, mut out: BlobWriter):
        for i in range(DMG_TYPE_COUNT):
            out.f32(self.multipliers[i])
        out.f32(self.crit_multiplier)
        out.f32(self.poise_resistance)

    @staticmethod
    def read_bin(mut reader: BlobReader) -> Self:
        var dt = Self()
        for i in range(DMG_TYPE_COUNT):
            dt.multipliers[i] = max(Float32(0.0), _fin_f32(reader.f32(), 1.0))
        dt.crit_multiplier = max(Float32(1.0), _fin_f32(reader.f32(), 1.5))
        dt.poise_resistance = max(Float32(0.05), _fin_f32(reader.f32(), 1.0))
        return dt


@fieldwise_init
struct CombatStateComponent(SerializableComponent):
    """Rollback-deterministic combat actor state (`ComponentRegistry`-serializable)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.CombatStateComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "CombatStateComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("GCBT")
    comptime SCHEMA_VERSION: Int = 4

    var hp: Float32
    var max_hp: Float32
    var poise: Float32
    var max_poise: Float32
    var poise_regen_per_sec: Float32
    var poise_regen_delay_ticks: Int
    var iframe_ticks: Int
    var hitstop_ticks: Int
    var stagger_ticks: Int
    var attack_tick: Int
    var combo_step: Int
    var is_attacking: Bool
    var is_staggered: Bool
    var is_dead: Bool
    var team: Int
    var last_hit_attack_id: UInt64
    var recent_hit_attackers: SIMD[DType.int32, 8]
    var recent_hit_attack_ids: SIMD[DType.uint64, 8]
    var recent_hit_cursor: Int
    var damage_table: DamageTable
    var stamina: Float32
    var max_stamina: Float32
    var stamina_regen_per_sec: Float32
    var stamina_regen_delay_ticks: Int
    var guard_stamina_cost_scale: Float32
    var guarding: Bool
    var guard_damage_mitigation: Float32
    var guard_poise_mitigation: Float32
    var parry_window_sec: Float32
    var damage_buff_mult: Float32
    var damage_buff_sec: Float32
    var armor_mitigation: Float32
    var weapon_damage_bonus: Float32

    def __init__(
        out self,
        max_hp: Float32 = 100.0,
        max_poise: Float32 = 50.0,
        team: Int = 0,
    ):
        var safe_hp = max(Float32(1.0), _fin_f32(max_hp, 100.0))
        var safe_poise = max(Float32(1.0), _fin_f32(max_poise, 50.0))
        self.hp = safe_hp
        self.max_hp = safe_hp
        self.poise = safe_poise
        self.max_poise = safe_poise
        self.poise_regen_per_sec = 12.0
        self.poise_regen_delay_ticks = 0
        self.iframe_ticks = 0
        self.hitstop_ticks = 0
        self.stagger_ticks = 0
        self.attack_tick = 0
        self.combo_step = 0
        self.is_attacking = False
        self.is_staggered = False
        self.is_dead = False
        self.team = team
        self.last_hit_attack_id = UInt64(0)
        self.recent_hit_attackers = SIMD[DType.int32, 8](0)
        self.recent_hit_attack_ids = SIMD[DType.uint64, 8](0)
        self.recent_hit_cursor = 0
        self.damage_table = DamageTable()
        self.stamina = Float32(100.0)
        self.max_stamina = Float32(100.0)
        self.stamina_regen_per_sec = Float32(25.0)
        self.stamina_regen_delay_ticks = 0
        self.guard_stamina_cost_scale = Float32(1.0)
        self.guarding = False
        self.guard_damage_mitigation = Float32(0.65)
        self.guard_poise_mitigation = Float32(0.50)
        self.parry_window_sec = Float32(0.0)
        self.damage_buff_mult = Float32(1.0)
        self.damage_buff_sec = Float32(0.0)
        self.armor_mitigation = Float32(0.0)
        self.weapon_damage_bonus = Float32(0.0)

    def start_guard(mut self, parry_window_sec: Float32 = Float32(0.20)):
        """Enters guard stance and opens a `parry_window_sec` perfect-parry window (`#095`)."""
        self.guarding = True
        self.parry_window_sec = max(Float32(0.0), _fin_f32(parry_window_sec, 0.0))

    def stop_guard(mut self):
        self.guarding = False
        self.parry_window_sec = Float32(0.0)

    def has_recent_hit(self, attacker_id: Int, attack_id: UInt64) -> Bool:
        """Returns True if `(attacker_id, attack_id)` is present in the 8-slot dedup ring."""
        if attack_id == UInt64(0):
            return False
        var aid32 = Int32(attacker_id)
        for i in range(COMBAT_HIT_DEDUP_SLOTS):
            if self.recent_hit_attack_ids[i] == attack_id and self.recent_hit_attackers[i] == aid32:
                return True
        return False

    def record_recent_hit(mut self, attacker_id: Int, attack_id: UInt64):
        """Records `(attacker_id, attack_id)` into the 8-slot dedup ring (and syncs `last_hit_attack_id`)."""
        self.last_hit_attack_id = attack_id
        if attack_id == UInt64(0):
            return
        var slot = self.recent_hit_cursor & (COMBAT_HIT_DEDUP_SLOTS - 1)
        self.recent_hit_attackers[slot] = Int32(attacker_id)
        self.recent_hit_attack_ids[slot] = attack_id
        self.recent_hit_cursor = (slot + 1) & (COMBAT_HIT_DEDUP_SLOTS - 1)

    def clear_recent_hits(mut self):
        self.recent_hit_attackers = SIMD[DType.int32, 8](0)
        self.recent_hit_attack_ids = SIMD[DType.uint64, 8](0)
        self.recent_hit_cursor = 0
        self.last_hit_attack_id = UInt64(0)

    def write_bin(self, mut out: BlobWriter):
        out.f32(self.hp)
        out.f32(self.max_hp)
        out.f32(self.poise)
        out.f32(self.max_poise)
        out.f32(self.poise_regen_per_sec)
        out.integer(self.poise_regen_delay_ticks)
        out.integer(self.iframe_ticks)
        out.integer(self.hitstop_ticks)
        out.integer(self.stagger_ticks)
        out.integer(self.attack_tick)
        out.integer(self.combo_step)
        out.boolean(self.is_attacking)
        out.boolean(self.is_staggered)
        out.boolean(self.is_dead)
        out.integer(self.team)
        out.u64(self.last_hit_attack_id)
        self.damage_table.write_bin(out)
        out.integer(self.recent_hit_cursor & (COMBAT_HIT_DEDUP_SLOTS - 1))
        for i in range(COMBAT_HIT_DEDUP_SLOTS):
            out.integer(Int(self.recent_hit_attackers[i]))
            out.u64(self.recent_hit_attack_ids[i])
        out.f32(self.stamina)
        out.f32(self.max_stamina)
        out.boolean(self.guarding)
        out.f32(self.guard_damage_mitigation)
        out.f32(self.guard_poise_mitigation)
        out.f32(self.parry_window_sec)
        out.f32(self.damage_buff_mult)
        out.f32(self.damage_buff_sec)
        out.f32(self.armor_mitigation)
        out.f32(self.weapon_damage_bonus)
        out.f32(self.stamina_regen_per_sec)
        out.integer(self.stamina_regen_delay_ticks)
        out.f32(self.guard_stamina_cost_scale)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var c = Self()
        c.hp = max(Float32(0.0), _fin_f32(reader.f32(), 100.0))
        c.max_hp = max(Float32(1.0), _fin_f32(reader.f32(), 100.0))
        c.poise = max(Float32(0.0), _fin_f32(reader.f32(), 50.0))
        c.max_poise = max(Float32(1.0), _fin_f32(reader.f32(), 50.0))
        c.poise_regen_per_sec = max(Float32(0.0), _fin_f32(reader.f32(), 12.0))
        c.poise_regen_delay_ticks = max(0, reader.integer())
        c.iframe_ticks = max(0, reader.integer())
        c.hitstop_ticks = max(0, reader.integer())
        c.stagger_ticks = max(0, reader.integer())
        c.attack_tick = max(0, reader.integer())
        c.combo_step = max(0, reader.integer())
        c.is_attacking = reader.boolean()
        c.is_staggered = reader.boolean()
        c.is_dead = reader.boolean()
        c.team = reader.integer()
        c.last_hit_attack_id = reader.u64()
        c.damage_table = DamageTable.read_bin(reader)
        if version >= 2:
            c.recent_hit_cursor = reader.integer() & (COMBAT_HIT_DEDUP_SLOTS - 1)
            for i in range(COMBAT_HIT_DEDUP_SLOTS):
                c.recent_hit_attackers[i] = Int32(reader.integer())
                c.recent_hit_attack_ids[i] = reader.u64()
        if version >= 3:
            c.stamina = max(Float32(0.0), _fin_f32(reader.f32(), 100.0))
            c.max_stamina = max(Float32(1.0), _fin_f32(reader.f32(), 100.0))
            c.guarding = reader.boolean()
            c.guard_damage_mitigation = max(Float32(0.0), min(Float32(0.95), _fin_f32(reader.f32(), 0.65)))
            c.guard_poise_mitigation = max(Float32(0.0), min(Float32(0.95), _fin_f32(reader.f32(), 0.50)))
            c.parry_window_sec = max(Float32(0.0), _fin_f32(reader.f32(), 0.0))
            c.damage_buff_mult = max(Float32(0.0), _fin_f32(reader.f32(), 1.0))
            c.damage_buff_sec = max(Float32(0.0), _fin_f32(reader.f32(), 0.0))
            c.armor_mitigation = max(Float32(0.0), min(Float32(0.85), _fin_f32(reader.f32(), 0.0)))
            c.weapon_damage_bonus = max(Float32(0.0), _fin_f32(reader.f32(), 0.0))
        if version >= 4:
            c.stamina_regen_per_sec = max(Float32(0.0), _fin_f32(reader.f32(), 25.0))
            c.stamina_regen_delay_ticks = max(0, reader.integer())
            c.guard_stamina_cost_scale = max(Float32(0.0), _fin_f32(reader.f32(), 1.0))
        return c^

    def write_json(self) -> String:
        var s = String("{")
        s += '"hp":' + _f32_str(self.hp)
        s += ',"max_hp":' + _f32_str(self.max_hp)
        s += ',"poise":' + _f32_str(self.poise)
        s += ',"max_poise":' + _f32_str(self.max_poise)
        s += ',"poise_regen_per_sec":' + _f32_str(self.poise_regen_per_sec)
        s += ',"poise_regen_delay_ticks":' + String(self.poise_regen_delay_ticks)
        s += ',"iframe_ticks":' + String(self.iframe_ticks)
        s += ',"hitstop_ticks":' + String(self.hitstop_ticks)
        s += ',"stagger_ticks":' + String(self.stagger_ticks)
        s += ',"attack_tick":' + String(self.attack_tick)
        s += ',"combo_step":' + String(self.combo_step)
        s += ',"is_attacking":' + ("true" if self.is_attacking else "false")
        s += ',"is_staggered":' + ("true" if self.is_staggered else "false")
        s += ',"is_dead":' + ("true" if self.is_dead else "false")
        s += ',"team":' + String(self.team)
        s += ',"last_hit_attack_id":' + String(self.last_hit_attack_id)
        s += ',"recent_hit_cursor":' + String(self.recent_hit_cursor & (COMBAT_HIT_DEDUP_SLOTS - 1))
        s += ',"recent_hit_attackers":['
        for i in range(COMBAT_HIT_DEDUP_SLOTS):
            if i > 0:
                s += ","
            s += String(Int(self.recent_hit_attackers[i]))
        s += '],"recent_hit_attack_ids":['
        for i in range(COMBAT_HIT_DEDUP_SLOTS):
            if i > 0:
                s += ","
            s += String(self.recent_hit_attack_ids[i])
        s += '],"damage_table":{"multipliers":['
        for i in range(DMG_TYPE_COUNT):
            if i > 0:
                s += ","
            s += _f32_str(self.damage_table.multipliers[i])
        s += '],"crit_multiplier":' + _f32_str(self.damage_table.crit_multiplier)
        s += ',"poise_resistance":' + _f32_str(self.damage_table.poise_resistance)
        s += '},"stamina":' + _f32_str(self.stamina)
        s += ',"max_stamina":' + _f32_str(self.max_stamina)
        s += ',"stamina_regen_per_sec":' + _f32_str(self.stamina_regen_per_sec)
        s += ',"stamina_regen_delay_ticks":' + String(self.stamina_regen_delay_ticks)
        s += ',"guard_stamina_cost_scale":' + _f32_str(self.guard_stamina_cost_scale)
        s += ',"guarding":' + ("true" if self.guarding else "false")
        s += ',"guard_damage_mitigation":' + _f32_str(self.guard_damage_mitigation)
        s += ',"guard_poise_mitigation":' + _f32_str(self.guard_poise_mitigation)
        s += ',"parry_window_sec":' + _f32_str(self.parry_window_sec)
        s += ',"damage_buff_mult":' + _f32_str(self.damage_buff_mult)
        s += ',"damage_buff_sec":' + _f32_str(self.damage_buff_sec)
        s += ',"armor_mitigation":' + _f32_str(self.armor_mitigation)
        s += ',"weapon_damage_bonus":' + _f32_str(self.weapon_damage_bonus)
        s += "}"
        return s

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var c = Self()
        c.hp = Float32(doc.number(doc.object_get(node, "hp"), 100.0))
        c.max_hp = max(Float32(1.0), Float32(doc.number(doc.object_get(node, "max_hp"), 100.0)))
        c.poise = Float32(doc.number(doc.object_get(node, "poise"), 50.0))
        c.max_poise = max(Float32(1.0), Float32(doc.number(doc.object_get(node, "max_poise"), 50.0)))
        c.poise_regen_per_sec = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "poise_regen_per_sec"), 12.0)))
        c.poise_regen_delay_ticks = max(0, doc.integer(doc.object_get(node, "poise_regen_delay_ticks"), 0))
        c.iframe_ticks = max(0, doc.integer(doc.object_get(node, "iframe_ticks"), 0))
        c.hitstop_ticks = max(0, doc.integer(doc.object_get(node, "hitstop_ticks"), 0))
        c.stagger_ticks = max(0, doc.integer(doc.object_get(node, "stagger_ticks"), 0))
        c.attack_tick = max(0, doc.integer(doc.object_get(node, "attack_tick"), 0))
        c.combo_step = max(0, doc.integer(doc.object_get(node, "combo_step"), 0))
        c.is_attacking = doc.boolean(doc.object_get(node, "is_attacking"), False)
        c.is_staggered = doc.boolean(doc.object_get(node, "is_staggered"), False)
        c.is_dead = doc.boolean(doc.object_get(node, "is_dead"), False)
        c.team = doc.integer(doc.object_get(node, "team"), 0)
        c.last_hit_attack_id = doc.u64(doc.object_get(node, "last_hit_attack_id"), UInt64(0))
        c.recent_hit_cursor = doc.integer(doc.object_get(node, "recent_hit_cursor"), 0) & (COMBAT_HIT_DEDUP_SLOTS - 1)
        var r_att = doc.object_get(node, "recent_hit_attackers")
        if r_att >= 0:
            var rn = min(COMBAT_HIT_DEDUP_SLOTS, doc.array_size(r_att))
            for i in range(rn):
                c.recent_hit_attackers[i] = Int32(doc.integer(doc.at(r_att, i), 0))
        var r_ids = doc.object_get(node, "recent_hit_attack_ids")
        if r_ids >= 0:
            var rn = min(COMBAT_HIT_DEDUP_SLOTS, doc.array_size(r_ids))
            for i in range(rn):
                c.recent_hit_attack_ids[i] = doc.u64(doc.at(r_ids, i), UInt64(0))
        var dt_node = doc.object_get(node, "damage_table")
        if dt_node >= 0:
            var m_arr = doc.object_get(dt_node, "multipliers")
            if m_arr >= 0:
                var mn = min(DMG_TYPE_COUNT, doc.array_size(m_arr))
                for i in range(mn):
                    c.damage_table.set_multiplier(i, Float32(doc.number(doc.at(m_arr, i), 1.0)))
            c.damage_table.crit_multiplier = max(
                Float32(1.0), Float32(doc.number(doc.object_get(dt_node, "crit_multiplier"), 1.5))
            )
            c.damage_table.poise_resistance = max(
                Float32(0.05), Float32(doc.number(doc.object_get(dt_node, "poise_resistance"), 1.0))
            )
        c.stamina = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "stamina"), 100.0)))
        c.max_stamina = max(Float32(1.0), Float32(doc.number(doc.object_get(node, "max_stamina"), 100.0)))
        c.stamina_regen_per_sec = max(
            Float32(0.0), Float32(doc.number(doc.object_get(node, "stamina_regen_per_sec"), 25.0))
        )
        c.stamina_regen_delay_ticks = max(0, doc.integer(doc.object_get(node, "stamina_regen_delay_ticks"), 0))
        c.guard_stamina_cost_scale = max(
            Float32(0.0), Float32(doc.number(doc.object_get(node, "guard_stamina_cost_scale"), 1.0))
        )
        c.guarding = doc.boolean(doc.object_get(node, "guarding"), False)
        c.guard_damage_mitigation = max(
            Float32(0.0), min(Float32(0.95), Float32(doc.number(doc.object_get(node, "guard_damage_mitigation"), 0.65)))
        )
        c.guard_poise_mitigation = max(
            Float32(0.0), min(Float32(0.95), Float32(doc.number(doc.object_get(node, "guard_poise_mitigation"), 0.50)))
        )
        c.parry_window_sec = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "parry_window_sec"), 0.0)))
        c.damage_buff_mult = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "damage_buff_mult"), 1.0)))
        c.damage_buff_sec = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "damage_buff_sec"), 0.0)))
        c.armor_mitigation = max(
            Float32(0.0), min(Float32(0.85), Float32(doc.number(doc.object_get(node, "armor_mitigation"), 0.0)))
        )
        c.weapon_damage_bonus = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "weapon_damage_bonus"), 0.0)))
        return c^


@fieldwise_init
struct HitboxComponent(SerializableComponent):
    """Attack hitbox volume with `CombatTiming`-aligned active/chain frame windows and optional
    `owner_entity: UInt64` entity-bits binding for bone-socketed weapon hitboxes (`#095`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.HitboxComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "HitboxComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("GHIT")
    comptime SCHEMA_VERSION: Int = 3

    var active: Bool
    var owner_entity: UInt64
    var owner_slot: Int
    var attack_id: UInt64
    var team: Int
    var local_offset: Vec3
    var tip_offset: Vec3
    var prev_world_pos: Vec3
    var prev_attack_id: UInt64
    var has_prev_world_pos: Bool
    var radius: Float32
    var base_damage: Float32
    var poise_damage: Float32
    var damage_type: Int
    var knockback_impulse: Float32
    var hitstop_ticks: Int
    var iframe_grant_ticks: Int
    var active_start_tick: Int
    var active_end_tick: Int
    var chain_tick: Int

    def __init__(out self):
        self.active = False
        self.owner_entity = UInt64(0)
        self.owner_slot = -1
        self.attack_id = UInt64(1)
        self.team = 0
        self.local_offset = Vec3(0.0, 1.0, 0.8)
        self.tip_offset = Vec3(0.0, 0.0, 0.0)
        self.prev_world_pos = Vec3(0.0, 0.0, 0.0)
        self.prev_attack_id = UInt64(0)
        self.has_prev_world_pos = False
        self.radius = 0.65
        self.base_damage = 25.0
        self.poise_damage = 30.0
        self.damage_type = DMG_PHYSICAL
        self.knockback_impulse = 6.0
        self.hitstop_ticks = 4
        self.iframe_grant_ticks = 12
        self.active_start_tick = 4
        self.active_end_tick = 10
        self.chain_tick = 14

    def apply_combat_timing(mut self, timing: CombatTiming):
        """Syncs hitbox active/chain windows and reach directly from `flint.anim.combat_timing.CombatTiming`."""
        self.active_start_tick = timing.impact
        self.active_end_tick = timing.close
        self.chain_tick = timing.chain
        self.radius = max(Float32(0.1), timing.reach * Float32(0.5))

    def is_window_active(self, attack_tick: Int) -> Bool:
        return attack_tick >= self.active_start_tick and attack_tick < self.active_end_tick

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.active)
        out.u64(self.owner_entity)
        out.u64(self.attack_id)
        out.integer(self.team)
        out.vec3(self.local_offset)
        out.f32(self.radius)
        out.f32(self.base_damage)
        out.f32(self.poise_damage)
        out.integer(self.damage_type)
        out.f32(self.knockback_impulse)
        out.integer(self.hitstop_ticks)
        out.integer(self.iframe_grant_ticks)
        out.integer(self.active_start_tick)
        out.integer(self.active_end_tick)
        out.integer(self.chain_tick)
        out.integer(self.owner_slot)
        out.vec3(self.tip_offset)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var h = Self()
        h.active = reader.boolean()
        if version >= 2:
            h.owner_entity = reader.u64()
        else:
            var legacy_owner = reader.integer()
            h.owner_entity = UInt64(legacy_owner) if legacy_owner > 0 else UInt64(0)
        h.attack_id = reader.u64()
        h.team = reader.integer()
        h.local_offset = reader.vec3()
        h.radius = max(Float32(0.05), _fin_f32(reader.f32(), 0.65))
        h.base_damage = max(Float32(0.0), _fin_f32(reader.f32(), 25.0))
        h.poise_damage = max(Float32(0.0), _fin_f32(reader.f32(), 30.0))
        h.damage_type = reader.integer()
        h.knockback_impulse = max(Float32(0.0), _fin_f32(reader.f32(), 6.0))
        h.hitstop_ticks = max(0, reader.integer())
        h.iframe_grant_ticks = max(0, reader.integer())
        h.active_start_tick = max(0, reader.integer())
        h.active_end_tick = max(0, reader.integer())
        h.chain_tick = max(0, reader.integer())
        if version >= 3:
            h.owner_slot = reader.integer()
            h.tip_offset = reader.vec3()
        return h^

    def write_json_with_slot(self, owner_slot: Int) -> String:
        var s = String("{")
        s += '"active":' + ("true" if self.active else "false")
        s += ',"owner_entity":' + String(UInt64(0) if owner_slot >= 0 else self.owner_entity)
        s += ',"owner_slot":' + String(owner_slot)
        s += ',"attack_id":' + String(self.attack_id)
        s += ',"team":' + String(self.team)
        s += ',"local_offset":[' + _f32_str(self.local_offset.x) + "," + _f32_str(self.local_offset.y) + "," + _f32_str(self.local_offset.z) + "]"
        s += ',"tip_offset":[' + _f32_str(self.tip_offset.x) + "," + _f32_str(self.tip_offset.y) + "," + _f32_str(self.tip_offset.z) + "]"
        s += ',"radius":' + _f32_str(self.radius)
        s += ',"base_damage":' + _f32_str(self.base_damage)
        s += ',"poise_damage":' + _f32_str(self.poise_damage)
        s += ',"damage_type":' + String(self.damage_type)
        s += ',"knockback_impulse":' + _f32_str(self.knockback_impulse)
        s += ',"hitstop_ticks":' + String(self.hitstop_ticks)
        s += ',"iframe_grant_ticks":' + String(self.iframe_grant_ticks)
        s += ',"active_start_tick":' + String(self.active_start_tick)
        s += ',"active_end_tick":' + String(self.active_end_tick)
        s += ',"chain_tick":' + String(self.chain_tick)
        s += "}"
        return s

    def write_json(self) -> String:
        return self.write_json_with_slot(self.owner_slot)

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var h = Self()
        h.active = doc.boolean(doc.object_get(node, "active"), False)
        var oe_node = doc.object_get(node, "owner_entity")
        if oe_node >= 0:
            var signed_oe = doc.integer(oe_node, 0)
            h.owner_entity = UInt64(0) if signed_oe < 0 else doc.u64(oe_node, UInt64(0))
        h.owner_slot = doc.integer(doc.object_get(node, "owner_slot"), -1)
        h.attack_id = doc.u64(doc.object_get(node, "attack_id"), UInt64(1))
        h.team = doc.integer(doc.object_get(node, "team"), 0)
        var lo_arr = doc.object_get(node, "local_offset")
        if lo_arr >= 0 and doc.array_size(lo_arr) >= 3:
            h.local_offset = Vec3(
                Float32(doc.number(doc.at(lo_arr, 0), 0.0)),
                Float32(doc.number(doc.at(lo_arr, 1), 1.0)),
                Float32(doc.number(doc.at(lo_arr, 2), 0.8)),
            )
        var to_arr = doc.object_get(node, "tip_offset")
        if to_arr >= 0 and doc.array_size(to_arr) >= 3:
            h.tip_offset = Vec3(
                Float32(doc.number(doc.at(to_arr, 0), 0.0)),
                Float32(doc.number(doc.at(to_arr, 1), 0.0)),
                Float32(doc.number(doc.at(to_arr, 2), 0.0)),
            )
        h.radius = max(Float32(0.05), Float32(doc.number(doc.object_get(node, "radius"), 0.65)))
        h.base_damage = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "base_damage"), 25.0)))
        h.poise_damage = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "poise_damage"), 30.0)))
        h.damage_type = doc.integer(doc.object_get(node, "damage_type"), DMG_PHYSICAL)
        h.knockback_impulse = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "knockback_impulse"), 6.0)))
        h.hitstop_ticks = max(0, doc.integer(doc.object_get(node, "hitstop_ticks"), 4))
        h.iframe_grant_ticks = max(0, doc.integer(doc.object_get(node, "iframe_grant_ticks"), 12))
        h.active_start_tick = max(0, doc.integer(doc.object_get(node, "active_start_tick"), 4))
        h.active_end_tick = max(0, doc.integer(doc.object_get(node, "active_end_tick"), 10))
        h.chain_tick = max(0, doc.integer(doc.object_get(node, "chain_tick"), 14))
        return h^


struct HurtboxComponent(SerializableComponent):
    """Vulnerable hurt volume (sphere or vertical capsule via `half_height`) with per-zone damage/poise
    multipliers and optional `owner_entity: UInt64` binding for multi-zone bone-socket hurtboxes (`#095`)."""
    comptime COMPONENT_ID: UInt64 = comp_hash64("flint.gameplay.HurtboxComponent")
    comptime STORAGE_MODE: Int = STORAGE_TABLE
    comptime SCHEMA_NAME: StaticString = "HurtboxComponent"
    comptime SCHEMA_FOURCC: UInt32 = fourcc("GHRT")
    comptime SCHEMA_VERSION: Int = 3

    var enabled: Bool
    var local_offset: Vec3
    var radius: Float32
    var damage_multiplier: Float32
    var poise_multiplier: Float32
    var owner_entity: UInt64
    var owner_slot: Int
    var half_height: Float32

    def __init__(
        out self,
        enabled: Bool = True,
        local_offset: Vec3 = Vec3(0.0, 0.9, 0.0),
        radius: Float32 = 0.5,
        damage_multiplier: Float32 = 1.0,
        poise_multiplier: Float32 = 1.0,
        owner_entity: UInt64 = UInt64(0),
        half_height: Float32 = 0.0,
        owner_slot: Int = -1,
    ):
        self.enabled = enabled
        self.local_offset = local_offset
        self.radius = radius
        self.damage_multiplier = damage_multiplier
        self.poise_multiplier = poise_multiplier
        self.owner_entity = owner_entity
        self.owner_slot = owner_slot
        self.half_height = max(Float32(0.0), _fin_f32(half_height, 0.0))

    def __init__(out self, *, copy: Self):
        self.enabled = copy.enabled
        self.local_offset = copy.local_offset
        self.radius = copy.radius
        self.damage_multiplier = copy.damage_multiplier
        self.poise_multiplier = copy.poise_multiplier
        self.owner_entity = copy.owner_entity
        self.owner_slot = copy.owner_slot
        self.half_height = copy.half_height

    def write_bin(self, mut out: BlobWriter):
        out.boolean(self.enabled)
        out.vec3(self.local_offset)
        out.f32(self.radius)
        out.f32(self.damage_multiplier)
        out.f32(self.poise_multiplier)
        out.u64(self.owner_entity)
        out.integer(self.owner_slot)
        out.f32(self.half_height)

    @staticmethod
    def read_bin(mut reader: BlobReader, version: Int) raises -> Self:
        var h = Self()
        h.enabled = reader.boolean()
        h.local_offset = reader.vec3()
        h.radius = max(Float32(0.05), _fin_f32(reader.f32(), 0.5))
        h.damage_multiplier = max(Float32(0.0), _fin_f32(reader.f32(), 1.0))
        h.poise_multiplier = max(Float32(0.0), _fin_f32(reader.f32(), 1.0))
        if version >= 2:
            h.owner_entity = reader.u64()
        if version >= 3:
            h.owner_slot = reader.integer()
            h.half_height = max(Float32(0.0), _fin_f32(reader.f32(), 0.0))
        return h^

    def write_json_with_slot(self, owner_slot: Int) -> String:
        var s = String("{")
        s += '"enabled":' + ("true" if self.enabled else "false")
        s += ',"local_offset":[' + _f32_str(self.local_offset.x) + "," + _f32_str(self.local_offset.y) + "," + _f32_str(self.local_offset.z) + "]"
        s += ',"radius":' + _f32_str(self.radius)
        s += ',"damage_multiplier":' + _f32_str(self.damage_multiplier)
        s += ',"poise_multiplier":' + _f32_str(self.poise_multiplier)
        s += ',"owner_entity":' + String(UInt64(0) if owner_slot >= 0 else self.owner_entity)
        s += ',"owner_slot":' + String(owner_slot)
        s += ',"half_height":' + _f32_str(self.half_height)
        s += "}"
        return s

    def write_json(self) -> String:
        return self.write_json_with_slot(self.owner_slot)

    @staticmethod
    def read_json(doc: JsonDocument, node: Int) raises -> Self:
        var h = Self()
        h.enabled = doc.boolean(doc.object_get(node, "enabled"), True)
        var lo_arr = doc.object_get(node, "local_offset")
        if lo_arr >= 0 and doc.array_size(lo_arr) >= 3:
            h.local_offset = Vec3(
                Float32(doc.number(doc.at(lo_arr, 0), 0.0)),
                Float32(doc.number(doc.at(lo_arr, 1), 0.9)),
                Float32(doc.number(doc.at(lo_arr, 2), 0.0)),
            )
        h.radius = max(Float32(0.05), Float32(doc.number(doc.object_get(node, "radius"), 0.5)))
        h.damage_multiplier = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "damage_multiplier"), 1.0)))
        h.poise_multiplier = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "poise_multiplier"), 1.0)))
        var oe_node = doc.object_get(node, "owner_entity")
        if oe_node >= 0:
            var signed_oe = doc.integer(oe_node, 0)
            h.owner_entity = UInt64(0) if signed_oe < 0 else doc.u64(oe_node, UInt64(0))
        h.owner_slot = doc.integer(doc.object_get(node, "owner_slot"), -1)
        h.half_height = max(Float32(0.0), Float32(doc.number(doc.object_get(node, "half_height"), 0.0)))
        return h^


@fieldwise_init
struct DamageEvent(Copyable, ImplicitlyCopyable, Movable):
    """Emitted when a hitbox connects with a non-immune hurtbox (including block & parry outcomes)."""
    var attacker_id: Int
    var defender_id: Int
    var attack_id: UInt64
    var final_damage: Float32
    var poise_damage: Float32
    var caused_stagger: Bool
    var caused_kill: Bool
    var hit_point: Vec3
    var knockback_vel: Vec3
    var hitstop_ticks: Int
    var damage_type: Int
    var was_blocked: Bool
    var was_parried: Bool
    var caused_guard_break: Bool

    def __init__(out self):
        self.attacker_id = -1
        self.defender_id = -1
        self.attack_id = UInt64(0)
        self.final_damage = 0.0
        self.poise_damage = 0.0
        self.caused_stagger = False
        self.caused_kill = False
        self.hit_point = Vec3()
        self.knockback_vel = Vec3()
        self.hitstop_ticks = 0
        self.damage_type = DMG_PHYSICAL
        self.was_blocked = False
        self.was_parried = False
        self.caused_guard_break = False


def step_combat_tick(mut state: CombatStateComponent, dt_sec: Float32):
    """Advances one fixed simulation tick with hit-stop freeze, i-frames, stagger, guard/parry window,
    consumable damage buff decay, poise regen, and stamina regen (`#095`)."""
    if state.is_dead:
        return
    if state.hitstop_ticks > 0:
        state.hitstop_ticks -= 1
        return
    var safe_dt = max(Float32(0.0), min(Float32(0.25), _fin_f32(dt_sec, 0.0)))
    if state.parry_window_sec > Float32(0.0):
        state.parry_window_sec = max(Float32(0.0), state.parry_window_sec - safe_dt)
    if state.damage_buff_sec > Float32(0.0):
        state.damage_buff_sec = max(Float32(0.0), state.damage_buff_sec - safe_dt)
        if state.damage_buff_sec <= Float32(0.0):
            state.damage_buff_mult = Float32(1.0)
    if state.iframe_ticks > 0:
        state.iframe_ticks -= 1
    if state.stagger_ticks > 0:
        state.stagger_ticks -= 1
        if state.stagger_ticks == 0:
            state.is_staggered = False
    if state.is_attacking and not state.is_staggered:
        state.attack_tick += 1
    if state.poise_regen_delay_ticks > 0:
        state.poise_regen_delay_ticks -= 1
    elif not state.is_staggered and state.poise < state.max_poise:
        state.poise = min(state.max_poise, state.poise + state.poise_regen_per_sec * safe_dt)
    if state.stamina_regen_delay_ticks > 0:
        state.stamina_regen_delay_ticks -= 1
    elif not state.is_staggered and state.stamina < state.max_stamina:
        var regen_scale = Float32(0.35) if state.guarding else Float32(1.0)
        var regen_rate = max(Float32(0.0), _fin_f32(state.stamina_regen_per_sec, 25.0))
        state.stamina = min(state.max_stamina, state.stamina + regen_rate * regen_scale * safe_dt)


def evaluate_combat_hit(
    hitbox: HitboxComponent,
    hitbox_world_pos: Vec3,
    mut attacker_state: CombatStateComponent,
    hurtbox: HurtboxComponent,
    hurtbox_world_pos: Vec3,
    mut defender_state: CombatStateComponent,
    attacker_id: Int,
    defender_id: Int,
    is_crit: Bool = False,
    stagger_duration_ticks: Int = 24,
    prev_hitbox_world_pos: Vec3 = Vec3(0.0, 0.0, 0.0),
    use_swept_hitbox: Bool = False,
    hitbox_world_tip: Vec3 = Vec3(0.0, 0.0, 0.0),
    use_blade_segment: Bool = False,
    parry_stun_ticks: Int = 36,
    defender_forward: Vec3 = Vec3(0.0, 0.0, 0.0),
    guard_arc_cos: Float32 = Float32(0.0),
    guard_stamina_cost: Float32 = Float32(-1.0),
) -> Tuple[Bool, DamageEvent]:
    """Deterministically resolves one hitbox vs hurtbox overlap with swept-capsule / blade-segment
    anti-tunneling, equipment/buff scaling, directional guard-arc & stamina guard-break stagger,
    perfect-parry stun, `DamageTable`, poise/stagger break, i-frame immunity, duplicate-swing
    protection, and hit-stop (`#095`)."""
    var ev = DamageEvent()
    if not hitbox.active or not hurtbox.enabled or defender_state.is_dead:
        return (False, ev)
    if hitbox.team == defender_state.team:
        return (False, ev)
    if defender_state.iframe_ticks > 0:
        return (False, ev)
    if defender_state.has_recent_hit(attacker_id, hitbox.attack_id):
        return (False, ev)

    # Target hurtbox vertical capsule segment (collapses cleanly to sphere when half_height == 0)
    var hh = max(Float32(0.0), _fin_f32(hurtbox.half_height, 0.0))
    var hurt_a = hurtbox_world_pos - Vec3(0.0, hh, 0.0)
    var hurt_b = hurtbox_world_pos + Vec3(0.0, hh, 0.0)

    # Primary hitbox segment: swept motion (prev -> curr) and/or blade segment (origin -> tip)
    var swept_origin = (
        prev_hitbox_world_pos
        if use_swept_hitbox
        else (hitbox.prev_world_pos if hitbox.has_prev_world_pos else hitbox_world_pos)
    )
    var best = _closest_points_segments(swept_origin, hitbox_world_pos, hurt_a, hurt_b)
    if use_blade_segment:
        var blade_res = _closest_points_segments(hitbox_world_pos, hitbox_world_tip, hurt_a, hurt_b)
        if blade_res[0] < best[0]:
            best = blade_res
        if use_swept_hitbox or hitbox.has_prev_world_pos:
            var sweep_delta = hitbox_world_pos - swept_origin
            var prev_tip = hitbox_world_tip - sweep_delta
            var swept_tip_res = _closest_points_segments(prev_tip, hitbox_world_tip, hurt_a, hurt_b)
            if swept_tip_res[0] < best[0]:
                best = swept_tip_res

    var r_sum = hitbox.radius + hurtbox.radius
    var dist_sq = best[0]
    if dist_sq > r_sum * r_sum:
        return (False, ev)

    var hit_pt = (best[1] + best[2]) * Float32(0.5)
    var delta = best[2] - best[1]
    var dir = delta.normalized() if delta.length_squared() > Float32(1.0e-8) else Vec3(0.0, 0.0, 1.0)

    # Directional guard-arc check when non-zero `defender_forward` is supplied (`#095`)
    var guard_arc_ok = True
    var fwd_len2 = defender_forward.length_squared()
    if fwd_len2 > Float32(1.0e-8):
        var fwd_n = defender_forward * (Float32(1.0) / sqrt(fwd_len2))
        var to_att = hitbox_world_pos - hurtbox_world_pos
        if to_att.length_squared() <= Float32(1.0e-8):
            to_att = best[1] - best[2]
        if to_att.length_squared() <= Float32(1.0e-8):
            to_att = swept_origin - hurtbox_world_pos
        if to_att.length_squared() > Float32(1.0e-8):
            var to_att_n = to_att.normalized()
            var min_cos = max(Float32(-1.0), min(Float32(1.0), _fin_f32(guard_arc_cos, 0.0)))
            guard_arc_ok = fwd_n.dot(to_att_n) >= min_cos

    # Perfect parry: active guard within `parry_window_sec` & guard arc negates all damage and stuns attacker
    if (
        defender_state.guarding
        and not defender_state.is_staggered
        and guard_arc_ok
        and defender_state.parry_window_sec > Float32(0.0)
    ):
        defender_state.parry_window_sec = Float32(0.0)
        defender_state.record_recent_hit(attacker_id, hitbox.attack_id)
        defender_state.hitstop_ticks = max(defender_state.hitstop_ticks, hitbox.hitstop_ticks)
        attacker_state.is_staggered = True
        attacker_state.is_attacking = False
        attacker_state.stagger_ticks = max(attacker_state.stagger_ticks, max(1, parry_stun_ticks))
        attacker_state.hitstop_ticks = max(attacker_state.hitstop_ticks, hitbox.hitstop_ticks + 2)
        ev = DamageEvent(
            attacker_id=attacker_id,
            defender_id=defender_id,
            attack_id=hitbox.attack_id,
            final_damage=Float32(0.0),
            poise_damage=Float32(0.0),
            caused_stagger=True,
            caused_kill=False,
            hit_point=hit_pt,
            knockback_vel=Vec3(0.0, 0.0, 0.0),
            hitstop_ticks=hitbox.hitstop_ticks,
            damage_type=hitbox.damage_type,
            was_blocked=True,
            was_parried=True,
            caused_guard_break=False,
        )
        return (True, ev)

    var bonus_base = max(
        Float32(0.0),
        hitbox.base_damage + max(Float32(0.0), _fin_f32(attacker_state.weapon_damage_bonus, 0.0)),
    )
    var buff_mult = max(Float32(0.0), _fin_f32(attacker_state.damage_buff_mult, 1.0))
    var raw_dmg = bonus_base * buff_mult * hurtbox.damage_multiplier
    var final_dmg = defender_state.damage_table.compute_damage(raw_dmg, hitbox.damage_type, is_crit)
    if hitbox.damage_type != DMG_TRUE:
        var arm_mit = max(Float32(0.0), min(Float32(0.85), _fin_f32(defender_state.armor_mitigation, 0.0)))
        final_dmg *= (Float32(1.0) - arm_mit)
    var p_dmg = (
        hitbox.poise_damage
        * hurtbox.poise_multiplier
        / max(Float32(0.05), defender_state.damage_table.poise_resistance)
    )
    var kb_scale = Float32(1.0)
    var was_blocked = False
    var caused_guard_break = False
    if defender_state.guarding and not defender_state.is_staggered and guard_arc_ok:
        var stam_cost = (
            max(Float32(0.0), _fin_f32(guard_stamina_cost, 0.0))
            if guard_stamina_cost >= Float32(0.0)
            else max(
                Float32(5.0),
                (final_dmg * Float32(0.6) + p_dmg * Float32(0.8))
                * max(Float32(0.0), _fin_f32(defender_state.guard_stamina_cost_scale, 1.0)),
            )
        )
        var stam_before = max(Float32(0.0), _fin_f32(defender_state.stamina, 0.0))
        if stam_before > Float32(0.0):
            was_blocked = True
            var g_dmg_mit = max(Float32(0.0), min(Float32(0.95), _fin_f32(defender_state.guard_damage_mitigation, 0.65)))
            var g_poise_mit = max(Float32(0.0), min(Float32(0.95), _fin_f32(defender_state.guard_poise_mitigation, 0.50)))
            final_dmg *= (Float32(1.0) - g_dmg_mit)
            p_dmg *= (Float32(1.0) - g_poise_mit)
            kb_scale = Float32(0.4)
        defender_state.stamina = max(Float32(0.0), stam_before - stam_cost)
        if defender_state.stamina <= Float32(0.0):
            caused_guard_break = True
            defender_state.guarding = False
            defender_state.parry_window_sec = Float32(0.0)
            defender_state.stamina_regen_delay_ticks = 30
            kb_scale = Float32(1.0)
        else:
            defender_state.stamina_regen_delay_ticks = 20

    defender_state.hp = max(Float32(0.0), defender_state.hp - final_dmg)
    defender_state.poise = max(Float32(0.0), defender_state.poise - p_dmg)
    defender_state.poise_regen_delay_ticks = 30
    defender_state.record_recent_hit(attacker_id, hitbox.attack_id)
    defender_state.iframe_ticks = max(defender_state.iframe_ticks, hitbox.iframe_grant_ticks)
    defender_state.hitstop_ticks = max(defender_state.hitstop_ticks, hitbox.hitstop_ticks)
    attacker_state.hitstop_ticks = max(attacker_state.hitstop_ticks, hitbox.hitstop_ticks)

    var caused_stagger = False
    if (defender_state.poise <= Float32(0.0) or caused_guard_break) and defender_state.hp > Float32(0.0):
        caused_stagger = True
        defender_state.is_staggered = True
        defender_state.is_attacking = False
        defender_state.guarding = False
        defender_state.parry_window_sec = Float32(0.0)
        defender_state.stagger_ticks = max(defender_state.stagger_ticks, max(1, stagger_duration_ticks))
        if defender_state.poise <= Float32(0.0):
            defender_state.poise = defender_state.max_poise

    var caused_kill = False
    if defender_state.hp <= Float32(0.0):
        caused_kill = True
        defender_state.is_dead = True
        defender_state.is_attacking = False
        defender_state.guarding = False

    ev = DamageEvent(
        attacker_id=attacker_id,
        defender_id=defender_id,
        attack_id=hitbox.attack_id,
        final_damage=final_dmg,
        poise_damage=p_dmg,
        caused_stagger=caused_stagger,
        caused_kill=caused_kill,
        hit_point=hit_pt,
        knockback_vel=dir * (hitbox.knockback_impulse * kb_scale),
        hitstop_ticks=hitbox.hitstop_ticks,
        damage_type=hitbox.damage_type,
        was_blocked=was_blocked,
        was_parried=False,
        caused_guard_break=caused_guard_break,
    )
    return (True, ev)


def append_capped_damage_event(
    mut events: List[DamageEvent],
    ev: DamageEvent,
    max_events: Int = MAX_DAMAGE_EVENTS,
) -> Int:
    """Appends `ev` to a combat `damage_events` buffer while enforcing a strict upper bound
    (`max_events`, dropping the oldest entries when full so long sessions never leak memory, `#095`).
    Returns the number of evicted oldest events."""
    var cap = max(1, max_events)
    var evicted = 0
    if len(events) >= cap:
        var drop = len(events) - cap + 1
        var kept = List[DamageEvent](capacity=cap)
        for i in range(drop, len(events)):
            kept.append(events[i])
        events = kept^
        evicted = drop
    events.append(ev)
    return evicted


def drain_damage_events(mut events: List[DamageEvent]) -> List[DamageEvent]:
    """Zero-copy moves all queued `DamageEvent`s out of `events` and resets the buffer (`#095`)."""
    var out = List[DamageEvent]()
    swap(out, events)
    return out^


struct DamageEventRing(Copyable, Movable):
    """Bounded auto-draining combat `DamageEvent` buffer with lifetime drop accounting (`#095`)."""
    var events: List[DamageEvent]
    var max_events: Int
    var total_recorded: Int
    var total_evicted: Int

    def __init__(out self, max_events: Int = MAX_DAMAGE_EVENTS):
        self.events = List[DamageEvent]()
        self.max_events = max(1, max_events)
        self.total_recorded = 0
        self.total_evicted = 0

    def __init__(out self, *, copy: Self):
        self.events = copy.events.copy()
        self.max_events = copy.max_events
        self.total_recorded = copy.total_recorded
        self.total_evicted = copy.total_evicted

    def push(mut self, ev: DamageEvent):
        self.total_evicted += append_capped_damage_event(self.events, ev, self.max_events)
        self.total_recorded += 1

    def drain(mut self) -> List[DamageEvent]:
        return drain_damage_events(self.events)

    def clear(mut self):
        self.events.clear()
