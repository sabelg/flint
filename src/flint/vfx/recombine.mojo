"""10 Seed `.flvfx` Presets & Structural Recombination Engine (`flint.vfx.recombine`).

Implements the seed library and structural Effect-Tree recombination from
*3AGameFactory-VFX* (arXiv:2612.03822 Sec. 3.3):
  - `vfx_preset_names()` / `vfx_preset_by_name(name)`: 10 hand-tuned executable `.flvfx`
    seed presets spanning combat spells, impacts, character auras, portals, and ambience.
  - `recombine_effect_trees(base, donor, seed, bank)`: retains `base`'s primary silhouette
    (`main_form`) while grafting support, trail, detail, light, decal, and screen-layer
    elements + rewired `triggers`/`illuminates` relations from `donor`, returning the
    composite `EffectTree` together with its verified executor degradation report `rho`.
"""
from std.collections import List
from std.math import max, min

from flint.core.math import Quat, Vec3
from flint.vfx.asset_bank import VfxAssetBank
from flint.vfx.effect_tree import (
    EffectTree,
    VfxElement,
    VfxEnvelope,
    VfxRelation,
    VFX_ANCHOR_CHEST,
    VFX_ANCHOR_FEET,
    VFX_ANCHOR_HAND_R,
    VFX_ANCHOR_NONE,
    VFX_ANCHOR_ORBIT_BODY,
    VFX_BLEND_ADDITIVE,
    VFX_BLEND_ALPHA,
    VFX_CARRIER_BILLBOARD,
    VFX_CARRIER_DECAL,
    VFX_CARRIER_LIGHT,
    VFX_CARRIER_SCREEN,
    VFX_CARRIER_STRIP,
    VFX_CURVE_CONSTANT,
    VFX_CURVE_EASE_IN,
    VFX_CURVE_EASE_OUT,
    VFX_CURVE_FLICKER,
    VFX_CURVE_LINEAR_DOWN,
    VFX_CURVE_PULSE,
    VFX_KIND_PARTICLE,
    VFX_KIND_PARTICLE_STRIP,
    VFX_KIND_SCREEN,
    VFX_RATE_BURST,
    VFX_RATE_CONSTANT,
    VFX_RATE_EVENT_DRIVEN,
    VFX_RATE_PERIODIC_BURST,
    VFX_REL_EMITS,
    VFX_REL_ILLUMINATES,
    VFX_REL_TRIGGERS,
    VFX_ROLE_AMBIENT,
    VFX_ROLE_DETAIL,
    VFX_ROLE_EVENT_BURST,
    VFX_ROLE_LIGHT_SOURCE,
    VFX_ROLE_MAIN_FORM,
    VFX_ROLE_SUPPORT_FORM,
    VFX_ROLE_TRAIL,
    VFX_SPAWN_ARC_CIRCLE,
    VFX_SPAWN_BOX,
    VFX_SPAWN_CONE,
    VFX_SPAWN_HEMISPHERE,
    VFX_SPAWN_LINE,
    VFX_SPAWN_RING_STACK,
    VFX_SPAWN_SINGLE,
    VFX_SPAWN_SPHERE,
    VFX_SPAWN_TORUS,
)
from flint.vfx.executor import VfxDegradationReport, execute_effect_tree


def vfx_preset_names() -> List[String]:
    """Returns the 10 built-in executable `.flvfx` seed preset names."""
    var out = List[String]()
    out.append("fireball")
    out.append("fire_tornado")
    out.append("arcane_slash")
    out.append("lightning_strike")
    out.append("healing_aura")
    out.append("ground_slam")
    out.append("poison_cloud")
    out.append("portal_vortex")
    out.append("shield_impact")
    out.append("snow_ambience")
    return out^


def _preset_fireball() -> EffectTree:
    var t = EffectTree("fireball", "projectile", Float32(2.2), False, Float32(1.0))

    var core = VfxElement("core_plasma", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    core.envelope = VfxEnvelope(Float32(0.0), Float32(0.15), Float32(0.65), Float32(0.85), Float32(0.45), VFX_CURVE_EASE_OUT)
    core.spawn_topology = VFX_SPAWN_SPHERE
    core.spawn_rate_mode = VFX_RATE_CONSTANT
    core.spawn_count = 48
    core.spawn_radius = Float32(0.28)
    core.velocity = Vec3(0.0, 0.8, 0.0)
    core.velocity_spread = Float32(1.4)
    core.asset_ref = "bank:plasma_core{edge:soft}"
    core.color_start = Vec3(1.0, 0.72, 0.22)
    core.color_end = Vec3(0.95, 0.20, 0.04)
    core.emissive_boost = Float32(3.2)
    core.size_start = Float32(0.26)
    core.size_end = Float32(0.08)
    core.lifetime = Float32(0.55)
    core.motion_techniques.append("turbulence")
    t.elements.append(core^)

    var trail = VfxElement("flame_trail", VFX_KIND_PARTICLE, VFX_ROLE_TRAIL, VFX_ANCHOR_NONE)
    trail.envelope = VfxEnvelope(Float32(0.05), Float32(0.20), Float32(0.60), Float32(0.75), Float32(0.50), VFX_CURVE_EASE_OUT)
    trail.spawn_topology = VFX_SPAWN_CONE
    trail.spawn_count = 36
    trail.spawn_radius = Float32(0.22)
    trail.velocity = Vec3(0.0, 2.2, -1.6)
    trail.velocity_spread = Float32(1.8)
    trail.asset_ref = "bank:flame_plume{style:billow}"
    trail.color_start = Vec3(1.0, 0.45, 0.10)
    trail.color_end = Vec3(0.35, 0.08, 0.02)
    trail.emissive_boost = Float32(2.4)
    trail.size_start = Float32(0.22)
    trail.size_end = Float32(0.34)
    trail.lifetime = Float32(0.75)
    t.elements.append(trail^)

    var embers = VfxElement("hot_embers", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_NONE)
    embers.envelope = VfxEnvelope(Float32(0.10), Float32(0.15), Float32(0.60), Float32(0.75), Float32(0.55), VFX_CURVE_FLICKER)
    embers.spawn_topology = VFX_SPAWN_SPHERE
    embers.spawn_count = 40
    embers.spawn_radius = Float32(0.35)
    embers.velocity = Vec3(0.0, 1.8, 0.0)
    embers.velocity_spread = Float32(3.2)
    embers.gravity_scale = Float32(0.35)
    embers.asset_ref = "bank:ember{trail:short}"
    embers.color_start = Vec3(1.0, 0.85, 0.35)
    embers.color_end = Vec3(0.90, 0.25, 0.05)
    embers.emissive_boost = Float32(3.5)
    embers.size_start = Float32(0.05)
    embers.size_end = Float32(0.015)
    embers.lifetime = Float32(0.95)
    t.elements.append(embers^)

    var light = VfxElement("fire_light", VFX_KIND_PARTICLE, VFX_ROLE_LIGHT_SOURCE, VFX_ANCHOR_NONE)
    light.carrier = VFX_CARRIER_LIGHT
    light.envelope = VfxEnvelope(Float32(0.0), Float32(0.15), Float32(0.70), Float32(0.80), Float32(0.45), VFX_CURVE_FLICKER)
    light.color_start = Vec3(1.0, 0.55, 0.18)
    light.emissive_boost = Float32(4.0)
    light.light_radius = Float32(6.5)
    t.elements.append(light^)

    t.relations.append(VfxRelation("core_plasma", "flame_trail", VFX_REL_EMITS))
    t.relations.append(VfxRelation("core_plasma", "hot_embers", VFX_REL_EMITS))
    t.relations.append(VfxRelation("fire_light", "core_plasma", VFX_REL_ILLUMINATES))
    return t^


def _preset_fire_tornado() -> EffectTree:
    var t = EffectTree("fire_tornado", "vortex", Float32(4.0), False, Float32(1.2))

    var col = VfxElement("vortex_column", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    col.envelope = VfxEnvelope(Float32(0.0), Float32(0.40), Float32(1.20), Float32(1.40), Float32(0.90), VFX_CURVE_EASE_OUT)
    col.spawn_topology = VFX_SPAWN_RING_STACK
    col.spawn_count = 72
    col.spawn_radius = Float32(0.85)
    col.velocity = Vec3(0.0, 4.8, 0.0)
    col.velocity_spread = Float32(1.6)
    col.orbit_speed = Float32(7.5)
    col.turbulence_strength = Float32(1.4)
    col.motion_techniques.append("orbit")
    col.motion_techniques.append("turbulence")
    col.asset_ref = "bank:flame_plume{style:swirl}"
    col.color_start = Vec3(1.0, 0.60, 0.14)
    col.color_end = Vec3(0.85, 0.12, 0.02)
    col.emissive_boost = Float32(3.0)
    col.size_start = Float32(0.32)
    col.size_end = Float32(0.18)
    col.lifetime = Float32(1.1)
    t.elements.append(col^)

    var smoke = VfxElement("rising_smoke", VFX_KIND_PARTICLE, VFX_ROLE_SUPPORT_FORM, VFX_ANCHOR_NONE)
    smoke.envelope = VfxEnvelope(Float32(0.25), Float32(0.45), Float32(1.20), Float32(1.20), Float32(0.80), VFX_CURVE_EASE_OUT)
    smoke.spawn_topology = VFX_SPAWN_RING_STACK
    smoke.spawn_count = 36
    smoke.spawn_radius = Float32(1.10)
    smoke.offset = Vec3(0.0, 1.2, 0.0)
    smoke.velocity = Vec3(0.0, 3.2, 0.0)
    smoke.velocity_spread = Float32(1.9)
    smoke.blend = VFX_BLEND_ALPHA
    smoke.lit = True
    smoke.asset_ref = "bank:smoke_puff{density:thick}"
    smoke.color_start = Vec3(0.22, 0.18, 0.16)
    smoke.color_end = Vec3(0.08, 0.07, 0.07)
    smoke.emissive_boost = Float32(0.4)
    smoke.size_start = Float32(0.45)
    smoke.size_end = Float32(1.05)
    smoke.alpha_start = Float32(0.65)
    smoke.alpha_end = Float32(0.0)
    smoke.lifetime = Float32(1.6)
    t.elements.append(smoke^)

    var sparks = VfxElement("vortex_sparks", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_NONE)
    sparks.envelope = VfxEnvelope(Float32(0.15), Float32(0.30), Float32(1.30), Float32(1.30), Float32(0.85), VFX_CURVE_FLICKER)
    sparks.spawn_topology = VFX_SPAWN_TORUS
    sparks.spawn_count = 48
    sparks.spawn_radius = Float32(1.0)
    sparks.orbit_speed = Float32(9.0)
    sparks.velocity = Vec3(0.0, 5.2, 0.0)
    sparks.velocity_spread = Float32(2.6)
    sparks.motion_techniques.append("orbit")
    sparks.asset_ref = "bank:spark_streak{len:medium}"
    sparks.color_start = Vec3(1.0, 0.88, 0.42)
    sparks.color_end = Vec3(1.0, 0.35, 0.08)
    sparks.emissive_boost = Float32(3.8)
    sparks.size_start = Float32(0.06)
    sparks.size_end = Float32(0.02)
    sparks.lifetime = Float32(0.9)
    t.elements.append(sparks^)

    var light = VfxElement("vortex_light", VFX_KIND_PARTICLE, VFX_ROLE_LIGHT_SOURCE, VFX_ANCHOR_NONE)
    light.carrier = VFX_CARRIER_LIGHT
    light.envelope = VfxEnvelope(Float32(0.0), Float32(0.40), Float32(1.30), Float32(1.30), Float32(0.90), VFX_CURVE_FLICKER)
    light.offset = Vec3(0.0, 1.8, 0.0)
    light.color_start = Vec3(1.0, 0.50, 0.12)
    light.emissive_boost = Float32(5.0)
    light.light_radius = Float32(10.0)
    t.elements.append(light^)

    t.relations.append(VfxRelation("vortex_column", "rising_smoke", VFX_REL_EMITS))
    t.relations.append(VfxRelation("vortex_column", "vortex_sparks", VFX_REL_EMITS))
    t.relations.append(VfxRelation("vortex_light", "vortex_column", VFX_REL_ILLUMINATES))
    return t^


def _preset_arcane_slash() -> EffectTree:
    var t = EffectTree("arcane_slash", "melee", Float32(1.1), False, Float32(1.0))

    var arc = VfxElement("slash_ribbon", VFX_KIND_PARTICLE_STRIP, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_HAND_R)
    arc.carrier = VFX_CARRIER_STRIP
    arc.envelope = VfxEnvelope(Float32(0.0), Float32(0.08), Float32(0.22), Float32(0.20), Float32(0.35), VFX_CURVE_EASE_OUT)
    arc.spawn_topology = VFX_SPAWN_ARC_CIRCLE
    arc.spawn_rate_mode = VFX_RATE_BURST
    arc.spawn_count = 44
    arc.spawn_radius = Float32(0.95)
    arc.velocity = Vec3(2.8, 0.4, 3.6)
    arc.velocity_spread = Float32(1.2)
    arc.asset_ref = "bank:slash_arc{edge:sharp}"
    arc.color_start = Vec3(0.85, 0.35, 1.0)
    arc.color_end = Vec3(0.25, 0.65, 1.0)
    arc.emissive_boost = Float32(3.8)
    arc.size_start = Float32(0.18)
    arc.size_end = Float32(0.04)
    arc.lifetime = Float32(0.35)
    t.elements.append(arc^)

    var sparks = VfxElement("arcane_sparks", VFX_KIND_PARTICLE, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_HAND_R)
    sparks.envelope = VfxEnvelope(Float32(0.05), Float32(0.05), Float32(0.25), Float32(0.25), Float32(0.40), VFX_CURVE_LINEAR_DOWN)
    sparks.spawn_topology = VFX_SPAWN_CONE
    sparks.spawn_rate_mode = VFX_RATE_EVENT_DRIVEN
    sparks.spawn_count = 36
    sparks.spawn_radius = Float32(0.45)
    sparks.velocity = Vec3(1.5, 0.8, 4.0)
    sparks.velocity_spread = Float32(3.5)
    sparks.asset_ref = "bank:spark_streak{len:long}"
    sparks.color_start = Vec3(1.0, 0.70, 1.0)
    sparks.color_end = Vec3(0.40, 0.20, 0.95)
    sparks.emissive_boost = Float32(4.0)
    sparks.size_start = Float32(0.06)
    sparks.size_end = Float32(0.01)
    sparks.lifetime = Float32(0.45)
    t.elements.append(sparks^)

    var scr = VfxElement("slash_impulse", VFX_KIND_SCREEN, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_NONE)
    scr.carrier = VFX_CARRIER_SCREEN
    scr.envelope = VfxEnvelope(Float32(0.02), Float32(0.04), Float32(0.12), Float32(0.06), Float32(0.18), VFX_CURVE_PULSE)
    scr.motion_techniques.append("camera_punch")
    scr.appearance_techniques.append("flash")
    scr.appearance_techniques.append("chromatic")
    scr.screen_intensity = Float32(0.55)
    t.elements.append(scr^)

    t.relations.append(VfxRelation("slash_ribbon", "arcane_sparks", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("slash_ribbon", "slash_impulse", VFX_REL_TRIGGERS))
    return t^


def _preset_lightning_strike() -> EffectTree:
    var t = EffectTree("lightning_strike", "spell_impact", Float32(1.8), False, Float32(1.0))

    var bolt = VfxElement("main_bolt", VFX_KIND_PARTICLE_STRIP, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    bolt.carrier = VFX_CARRIER_STRIP
    bolt.envelope = VfxEnvelope(Float32(0.0), Float32(0.04), Float32(0.28), Float32(0.22), Float32(0.32), VFX_CURVE_FLICKER)
    bolt.spawn_topology = VFX_SPAWN_LINE
    bolt.spawn_rate_mode = VFX_RATE_PERIODIC_BURST
    bolt.spawn_count = 64
    bolt.spawn_radius = Float32(0.18)
    bolt.offset = Vec3(0.0, 3.5, 0.0)
    bolt.velocity = Vec3(0.0, -14.0, 0.0)
    bolt.velocity_spread = Float32(2.2)
    bolt.turbulence_strength = Float32(2.5)
    bolt.motion_techniques.append("turbulence")
    bolt.asset_ref = "bank:bolt_strip{jagged:high}"
    bolt.color_start = Vec3(0.70, 0.92, 1.0)
    bolt.color_end = Vec3(0.25, 0.55, 1.0)
    bolt.emissive_boost = Float32(5.5)
    bolt.size_start = Float32(0.16)
    bolt.size_end = Float32(0.04)
    bolt.lifetime = Float32(0.28)
    t.elements.append(bolt^)

    var sparks = VfxElement("ground_arcs", VFX_KIND_PARTICLE, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_NONE)
    sparks.envelope = VfxEnvelope(Float32(0.04), Float32(0.06), Float32(0.35), Float32(0.40), Float32(0.60), VFX_CURVE_EASE_OUT)
    sparks.spawn_topology = VFX_SPAWN_HEMISPHERE
    sparks.spawn_rate_mode = VFX_RATE_EVENT_DRIVEN
    sparks.spawn_count = 56
    sparks.spawn_radius = Float32(0.65)
    sparks.velocity = Vec3(0.0, 4.5, 0.0)
    sparks.velocity_spread = Float32(6.0)
    sparks.gravity_scale = Float32(1.0)
    sparks.asset_ref = "bank:spark_streak{len:long}"
    sparks.color_start = Vec3(0.85, 0.96, 1.0)
    sparks.color_end = Vec3(0.20, 0.45, 1.0)
    sparks.emissive_boost = Float32(4.2)
    sparks.size_start = Float32(0.06)
    sparks.size_end = Float32(0.015)
    sparks.lifetime = Float32(0.65)
    t.elements.append(sparks^)

    var scorch = VfxElement("scorch_mark", VFX_KIND_PARTICLE, VFX_ROLE_SUPPORT_FORM, VFX_ANCHOR_NONE)
    scorch.carrier = VFX_CARRIER_DECAL
    scorch.envelope = VfxEnvelope(Float32(0.05), Float32(0.08), Float32(0.60), Float32(0.60), Float32(0.45), VFX_CURVE_EASE_OUT)
    scorch.spawn_topology = VFX_SPAWN_SINGLE
    scorch.spawn_radius = Float32(1.45)
    scorch.asset_ref = "bank:scorch_decal{char:dark}"
    scorch.color_start = Vec3(0.12, 0.14, 0.18)
    scorch.alpha_start = Float32(0.85)
    t.elements.append(scorch^)

    var light = VfxElement("bolt_flash_light", VFX_KIND_PARTICLE, VFX_ROLE_LIGHT_SOURCE, VFX_ANCHOR_NONE)
    light.carrier = VFX_CARRIER_LIGHT
    light.envelope = VfxEnvelope(Float32(0.0), Float32(0.04), Float32(0.25), Float32(0.25), Float32(0.35), VFX_CURVE_FLICKER)
    light.offset = Vec3(0.0, 1.5, 0.0)
    light.color_start = Vec3(0.60, 0.85, 1.0)
    light.emissive_boost = Float32(7.5)
    light.light_radius = Float32(12.0)
    t.elements.append(light^)

    var scr = VfxElement("thunder_screen", VFX_KIND_SCREEN, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_NONE)
    scr.carrier = VFX_CARRIER_SCREEN
    scr.envelope = VfxEnvelope(Float32(0.02), Float32(0.04), Float32(0.18), Float32(0.10), Float32(0.25), VFX_CURVE_PULSE)
    scr.motion_techniques.append("camera_shake")
    scr.motion_techniques.append("hit_stop")
    scr.appearance_techniques.append("flash")
    scr.appearance_techniques.append("shockwave")
    scr.screen_intensity = Float32(0.85)
    t.elements.append(scr^)

    t.relations.append(VfxRelation("main_bolt", "ground_arcs", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("main_bolt", "scorch_mark", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("main_bolt", "thunder_screen", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("bolt_flash_light", "main_bolt", VFX_REL_ILLUMINATES))
    return t^


def _preset_healing_aura() -> EffectTree:
    var t = EffectTree("healing_aura", "buff_aura", Float32(3.0), True, Float32(1.0))

    var motes = VfxElement("healing_motes", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_FEET)
    motes.envelope = VfxEnvelope(Float32(0.0), Float32(0.30), Float32(1.20), Float32(1.20), Float32(0.30), VFX_CURVE_CONSTANT)
    motes.spawn_topology = VFX_SPAWN_ARC_CIRCLE
    motes.spawn_count = 44
    motes.spawn_radius = Float32(0.95)
    motes.velocity = Vec3(0.0, 1.6, 0.0)
    motes.velocity_spread = Float32(0.55)
    motes.drag = Float32(0.6)
    motes.asset_ref = "bank:glow_point{edge:soft}"
    motes.color_start = Vec3(0.30, 1.0, 0.62)
    motes.color_end = Vec3(0.85, 1.0, 0.45)
    motes.emissive_boost = Float32(2.6)
    motes.size_start = Float32(0.10)
    motes.size_end = Float32(0.02)
    motes.lifetime = Float32(1.3)
    t.elements.append(motes^)

    var wisps = VfxElement("orbit_wisps", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_ORBIT_BODY)
    wisps.envelope = VfxEnvelope(Float32(0.0), Float32(0.25), Float32(1.25), Float32(1.25), Float32(0.25), VFX_CURVE_CONSTANT)
    wisps.spawn_topology = VFX_SPAWN_TORUS
    wisps.spawn_count = 24
    wisps.spawn_radius = Float32(0.75)
    wisps.orbit_speed = Float32(3.5)
    wisps.motion_techniques.append("orbit")
    wisps.velocity = Vec3(0.0, 0.4, 0.0)
    wisps.velocity_spread = Float32(0.4)
    wisps.asset_ref = "bank:glow_point{core:bright}"
    wisps.color_start = Vec3(0.55, 1.0, 0.80)
    wisps.color_end = Vec3(0.20, 0.90, 0.45)
    wisps.emissive_boost = Float32(3.0)
    wisps.size_start = Float32(0.08)
    wisps.size_end = Float32(0.03)
    wisps.lifetime = Float32(0.9)
    t.elements.append(wisps^)

    var rune = VfxElement("ground_rune", VFX_KIND_PARTICLE, VFX_ROLE_SUPPORT_FORM, VFX_ANCHOR_FEET)
    rune.carrier = VFX_CARRIER_DECAL
    rune.envelope = VfxEnvelope(Float32(0.0), Float32(0.25), Float32(1.25), Float32(1.25), Float32(0.25), VFX_CURVE_CONSTANT)
    rune.spawn_topology = VFX_SPAWN_SINGLE
    rune.spawn_radius = Float32(1.20)
    rune.asset_ref = "bank:rune_ring{sigil:heal}"
    rune.color_start = Vec3(0.35, 1.0, 0.65)
    rune.alpha_start = Float32(0.75)
    t.elements.append(rune^)

    var light = VfxElement("aura_light", VFX_KIND_PARTICLE, VFX_ROLE_LIGHT_SOURCE, VFX_ANCHOR_CHEST)
    light.carrier = VFX_CARRIER_LIGHT
    light.envelope = VfxEnvelope(Float32(0.0), Float32(0.25), Float32(1.25), Float32(1.25), Float32(0.25), VFX_CURVE_CONSTANT)
    light.color_start = Vec3(0.35, 1.0, 0.62)
    light.emissive_boost = Float32(2.5)
    light.light_radius = Float32(5.5)
    t.elements.append(light^)

    t.relations.append(VfxRelation("aura_light", "healing_motes", VFX_REL_ILLUMINATES))
    return t^


def _preset_ground_slam() -> EffectTree:
    var t = EffectTree("ground_slam", "impact", Float32(1.9), False, Float32(1.2))

    var ring = VfxElement("shock_ring", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_FEET)
    ring.envelope = VfxEnvelope(Float32(0.0), Float32(0.06), Float32(0.32), Float32(0.35), Float32(0.55), VFX_CURVE_EASE_OUT)
    ring.spawn_topology = VFX_SPAWN_ARC_CIRCLE
    ring.spawn_rate_mode = VFX_RATE_BURST
    ring.spawn_count = 64
    ring.spawn_radius = Float32(0.55)
    ring.velocity = Vec3(0.0, 0.9, 0.0)
    ring.velocity_spread = Float32(6.5)
    ring.drag = Float32(2.2)
    ring.asset_ref = "bank:shockwave_ring{edge:crisp}"
    ring.color_start = Vec3(1.0, 0.82, 0.45)
    ring.color_end = Vec3(0.75, 0.42, 0.18)
    ring.emissive_boost = Float32(2.8)
    ring.size_start = Float32(0.24)
    ring.size_end = Float32(0.55)
    ring.lifetime = Float32(0.65)
    t.elements.append(ring^)

    var dust = VfxElement("radial_dust", VFX_KIND_PARTICLE, VFX_ROLE_SUPPORT_FORM, VFX_ANCHOR_FEET)
    dust.envelope = VfxEnvelope(Float32(0.04), Float32(0.10), Float32(0.45), Float32(0.60), Float32(0.65), VFX_CURVE_EASE_OUT)
    dust.spawn_topology = VFX_SPAWN_HEMISPHERE
    dust.spawn_rate_mode = VFX_RATE_BURST
    dust.spawn_count = 48
    dust.spawn_radius = Float32(0.85)
    dust.velocity = Vec3(0.0, 2.4, 0.0)
    dust.velocity_spread = Float32(4.2)
    dust.gravity_scale = Float32(0.45)
    dust.blend = VFX_BLEND_ALPHA
    dust.lit = True
    dust.asset_ref = "bank:dust_cloud{grain:coarse}"
    dust.color_start = Vec3(0.58, 0.48, 0.38)
    dust.color_end = Vec3(0.28, 0.24, 0.20)
    dust.emissive_boost = Float32(0.5)
    dust.size_start = Float32(0.32)
    dust.size_end = Float32(0.88)
    dust.alpha_start = Float32(0.75)
    dust.alpha_end = Float32(0.0)
    dust.lifetime = Float32(1.1)
    t.elements.append(dust^)

    var crater = VfxElement("impact_crater", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_FEET)
    crater.carrier = VFX_CARRIER_DECAL
    crater.envelope = VfxEnvelope(Float32(0.02), Float32(0.05), Float32(0.70), Float32(0.65), Float32(0.45), VFX_CURVE_EASE_OUT)
    crater.spawn_topology = VFX_SPAWN_SINGLE
    crater.spawn_radius = Float32(2.1)
    crater.asset_ref = "bank:scorch_decal{crack:radial}"
    crater.color_start = Vec3(0.18, 0.16, 0.14)
    crater.alpha_start = Float32(0.90)
    t.elements.append(crater^)

    var scr = VfxElement("slam_shake", VFX_KIND_SCREEN, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_NONE)
    scr.carrier = VFX_CARRIER_SCREEN
    scr.envelope = VfxEnvelope(Float32(0.0), Float32(0.04), Float32(0.22), Float32(0.12), Float32(0.25), VFX_CURVE_PULSE)
    scr.motion_techniques.append("camera_shake")
    scr.motion_techniques.append("camera_punch")
    scr.appearance_techniques.append("shockwave")
    scr.screen_intensity = Float32(0.90)
    t.elements.append(scr^)

    t.relations.append(VfxRelation("shock_ring", "radial_dust", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("shock_ring", "slam_shake", VFX_REL_TRIGGERS))
    return t^


def _preset_poison_cloud() -> EffectTree:
    var t = EffectTree("poison_cloud", "hazard", Float32(3.6), False, Float32(1.0))

    var mist = VfxElement("toxic_billow", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    mist.envelope = VfxEnvelope(Float32(0.0), Float32(0.45), Float32(1.00), Float32(1.20), Float32(0.85), VFX_CURVE_EASE_OUT)
    mist.spawn_topology = VFX_SPAWN_SPHERE
    mist.spawn_count = 52
    mist.spawn_radius = Float32(1.35)
    mist.offset = Vec3(0.0, 0.65, 0.0)
    mist.velocity = Vec3(0.0, 0.55, 0.0)
    mist.velocity_spread = Float32(1.2)
    mist.drag = Float32(1.8)
    mist.turbulence_strength = Float32(1.1)
    mist.motion_techniques.append("turbulence")
    mist.blend = VFX_BLEND_ALPHA
    mist.lit = True
    mist.asset_ref = "bank:smoke_puff{toxic:true}"
    mist.color_start = Vec3(0.32, 0.88, 0.20)
    mist.color_end = Vec3(0.10, 0.35, 0.08)
    mist.emissive_boost = Float32(1.1)
    mist.size_start = Float32(0.48)
    mist.size_end = Float32(1.15)
    mist.alpha_start = Float32(0.65)
    mist.alpha_end = Float32(0.0)
    mist.lifetime = Float32(1.8)
    t.elements.append(mist^)

    var spores = VfxElement("acid_spores", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_NONE)
    spores.envelope = VfxEnvelope(Float32(0.15), Float32(0.30), Float32(1.00), Float32(1.20), Float32(0.85), VFX_CURVE_FLICKER)
    spores.spawn_topology = VFX_SPAWN_HEMISPHERE
    spores.spawn_count = 32
    spores.spawn_radius = Float32(1.50)
    spores.velocity = Vec3(0.0, 0.9, 0.0)
    spores.velocity_spread = Float32(1.5)
    spores.asset_ref = "bank:glow_point{edge:soft}"
    spores.color_start = Vec3(0.65, 1.0, 0.25)
    spores.color_end = Vec3(0.25, 0.70, 0.10)
    spores.emissive_boost = Float32(2.4)
    spores.size_start = Float32(0.07)
    spores.size_end = Float32(0.02)
    spores.lifetime = Float32(1.2)
    t.elements.append(spores^)

    var pool = VfxElement("acid_puddle", VFX_KIND_PARTICLE, VFX_ROLE_SUPPORT_FORM, VFX_ANCHOR_NONE)
    pool.carrier = VFX_CARRIER_DECAL
    pool.envelope = VfxEnvelope(Float32(0.05), Float32(0.35), Float32(1.10), Float32(1.20), Float32(0.80), VFX_CURVE_EASE_OUT)
    pool.spawn_topology = VFX_SPAWN_SINGLE
    pool.spawn_radius = Float32(1.85)
    pool.asset_ref = "bank:scorch_decal{surface:wet}"
    pool.color_start = Vec3(0.24, 0.72, 0.16)
    pool.alpha_start = Float32(0.70)
    t.elements.append(pool^)

    var vig = VfxElement("poison_vignette", VFX_KIND_SCREEN, VFX_ROLE_AMBIENT, VFX_ANCHOR_NONE)
    vig.carrier = VFX_CARRIER_SCREEN
    vig.envelope = VfxEnvelope(Float32(0.10), Float32(0.40), Float32(1.00), Float32(1.10), Float32(0.80), VFX_CURVE_EASE_IN)
    vig.appearance_techniques.append("vignette")
    vig.screen_intensity = Float32(0.35)
    t.elements.append(vig^)

    t.relations.append(VfxRelation("toxic_billow", "acid_spores", VFX_REL_EMITS))
    return t^


def _preset_portal_vortex() -> EffectTree:
    var t = EffectTree("portal_vortex", "portal", Float32(3.5), True, Float32(1.0))

    var ring = VfxElement("portal_ring", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    ring.envelope = VfxEnvelope(Float32(0.0), Float32(0.30), Float32(1.45), Float32(1.45), Float32(0.30), VFX_CURVE_CONSTANT)
    ring.spawn_topology = VFX_SPAWN_TORUS
    ring.spawn_count = 68
    ring.spawn_radius = Float32(1.25)
    ring.offset = Vec3(0.0, 1.4, 0.0)
    ring.orbit_speed = Float32(5.2)
    ring.motion_techniques.append("orbit")
    ring.velocity = Vec3(0.0, 0.2, 0.0)
    ring.velocity_spread = Float32(0.85)
    ring.asset_ref = "bank:plasma_core{swirl:arcane}"
    ring.color_start = Vec3(0.62, 0.28, 1.0)
    ring.color_end = Vec3(0.18, 0.82, 1.0)
    ring.emissive_boost = Float32(3.6)
    ring.size_start = Float32(0.22)
    ring.size_end = Float32(0.06)
    ring.lifetime = Float32(0.85)
    t.elements.append(ring^)

    var sparks = VfxElement("portal_sparks", VFX_KIND_PARTICLE, VFX_ROLE_DETAIL, VFX_ANCHOR_NONE)
    sparks.envelope = VfxEnvelope(Float32(0.0), Float32(0.25), Float32(1.50), Float32(1.50), Float32(0.25), VFX_CURVE_CONSTANT)
    sparks.spawn_topology = VFX_SPAWN_ARC_CIRCLE
    sparks.spawn_count = 36
    sparks.spawn_radius = Float32(1.35)
    sparks.offset = Vec3(0.0, 1.4, 0.0)
    sparks.orbit_speed = Float32(-6.8)
    sparks.motion_techniques.append("orbit")
    sparks.motion_techniques.append("gather_scatter")
    sparks.velocity = Vec3(0.0, 0.0, 0.0)
    sparks.velocity_spread = Float32(1.6)
    sparks.asset_ref = "bank:spark_streak{len:medium}"
    sparks.color_start = Vec3(0.88, 0.65, 1.0)
    sparks.color_end = Vec3(0.25, 0.90, 1.0)
    sparks.emissive_boost = Float32(4.0)
    sparks.size_start = Float32(0.06)
    sparks.size_end = Float32(0.015)
    sparks.lifetime = Float32(0.75)
    t.elements.append(sparks^)

    var light = VfxElement("portal_light", VFX_KIND_PARTICLE, VFX_ROLE_LIGHT_SOURCE, VFX_ANCHOR_NONE)
    light.carrier = VFX_CARRIER_LIGHT
    light.envelope = VfxEnvelope(Float32(0.0), Float32(0.30), Float32(1.45), Float32(1.45), Float32(0.30), VFX_CURVE_CONSTANT)
    light.offset = Vec3(0.0, 1.4, 0.0)
    light.color_start = Vec3(0.55, 0.30, 1.0)
    light.emissive_boost = Float32(4.2)
    light.light_radius = Float32(8.5)
    t.elements.append(light^)

    t.relations.append(VfxRelation("portal_ring", "portal_sparks", VFX_REL_EMITS))
    t.relations.append(VfxRelation("portal_light", "portal_ring", VFX_REL_ILLUMINATES))
    return t^


def _preset_shield_impact() -> EffectTree:
    var t = EffectTree("shield_impact", "defense", Float32(1.0), False, Float32(1.0))

    var ripple = VfxElement("barrier_ripple", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_CHEST)
    ripple.envelope = VfxEnvelope(Float32(0.0), Float32(0.05), Float32(0.25), Float32(0.25), Float32(0.38), VFX_CURVE_EASE_OUT)
    ripple.spawn_topology = VFX_SPAWN_HEMISPHERE
    ripple.spawn_rate_mode = VFX_RATE_BURST
    ripple.spawn_count = 52
    ripple.spawn_radius = Float32(0.65)
    ripple.velocity = Vec3(0.0, 0.2, 1.8)
    ripple.velocity_spread = Float32(2.8)
    ripple.asset_ref = "bank:shockwave_ring{pattern:hex}"
    ripple.color_start = Vec3(0.30, 0.88, 1.0)
    ripple.color_end = Vec3(0.10, 0.42, 0.95)
    ripple.emissive_boost = Float32(3.6)
    ripple.size_start = Float32(0.18)
    ripple.size_end = Float32(0.42)
    ripple.lifetime = Float32(0.45)
    t.elements.append(ripple^)

    var deflect = VfxElement("deflect_sparks", VFX_KIND_PARTICLE, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_CHEST)
    deflect.envelope = VfxEnvelope(Float32(0.02), Float32(0.04), Float32(0.20), Float32(0.22), Float32(0.40), VFX_CURVE_LINEAR_DOWN)
    deflect.spawn_topology = VFX_SPAWN_CONE
    deflect.spawn_rate_mode = VFX_RATE_EVENT_DRIVEN
    deflect.spawn_count = 36
    deflect.spawn_radius = Float32(0.35)
    deflect.velocity = Vec3(0.0, 1.2, 4.5)
    deflect.velocity_spread = Float32(4.0)
    deflect.gravity_scale = Float32(0.6)
    deflect.asset_ref = "bank:spark_streak{len:medium}"
    deflect.color_start = Vec3(0.80, 0.98, 1.0)
    deflect.color_end = Vec3(0.25, 0.65, 1.0)
    deflect.emissive_boost = Float32(4.2)
    deflect.size_start = Float32(0.05)
    deflect.size_end = Float32(0.015)
    deflect.lifetime = Float32(0.42)
    t.elements.append(deflect^)

    var scr = VfxElement("parry_feel", VFX_KIND_SCREEN, VFX_ROLE_EVENT_BURST, VFX_ANCHOR_NONE)
    scr.carrier = VFX_CARRIER_SCREEN
    scr.envelope = VfxEnvelope(Float32(0.0), Float32(0.03), Float32(0.12), Float32(0.08), Float32(0.18), VFX_CURVE_PULSE)
    scr.motion_techniques.append("hit_stop")
    scr.motion_techniques.append("camera_punch")
    scr.appearance_techniques.append("flash")
    scr.screen_intensity = Float32(0.65)
    t.elements.append(scr^)

    t.relations.append(VfxRelation("barrier_ripple", "deflect_sparks", VFX_REL_TRIGGERS))
    t.relations.append(VfxRelation("barrier_ripple", "parry_feel", VFX_REL_TRIGGERS))
    return t^


def _preset_snow_ambience() -> EffectTree:
    var t = EffectTree("snow_ambience", "ambience", Float32(6.0), True, Float32(1.0))

    var flakes = VfxElement("snowflakes", VFX_KIND_PARTICLE, VFX_ROLE_MAIN_FORM, VFX_ANCHOR_NONE)
    flakes.envelope = VfxEnvelope(Float32(0.0), Float32(0.50), Float32(2.50), Float32(2.50), Float32(0.50), VFX_CURVE_CONSTANT)
    flakes.spawn_topology = VFX_SPAWN_BOX
    flakes.spawn_count = 64
    flakes.spawn_radius = Float32(6.5)
    flakes.offset = Vec3(0.0, 5.5, 0.0)
    flakes.velocity = Vec3(0.45, -1.25, 0.25)
    flakes.velocity_spread = Float32(0.65)
    flakes.drag = Float32(0.4)
    flakes.turbulence_strength = Float32(0.55)
    flakes.motion_techniques.append("turbulence")
    flakes.blend = VFX_BLEND_ALPHA
    flakes.lit = True
    flakes.asset_ref = "bank:snow_flake{soft:true}"
    flakes.color_start = Vec3(0.92, 0.96, 1.0)
    flakes.color_end = Vec3(0.85, 0.90, 0.98)
    flakes.emissive_boost = Float32(0.85)
    flakes.size_start = Float32(0.07)
    flakes.size_end = Float32(0.05)
    flakes.alpha_start = Float32(0.85)
    flakes.alpha_end = Float32(0.0)
    flakes.lifetime = Float32(4.2)
    t.elements.append(flakes^)

    var mist = VfxElement("frost_mist", VFX_KIND_PARTICLE, VFX_ROLE_AMBIENT, VFX_ANCHOR_NONE)
    mist.envelope = VfxEnvelope(Float32(0.0), Float32(0.50), Float32(2.50), Float32(2.50), Float32(0.50), VFX_CURVE_CONSTANT)
    mist.spawn_topology = VFX_SPAWN_BOX
    mist.spawn_count = 20
    mist.spawn_radius = Float32(5.0)
    mist.offset = Vec3(0.0, 0.35, 0.0)
    mist.velocity = Vec3(0.6, 0.05, 0.2)
    mist.velocity_spread = Float32(0.4)
    mist.blend = VFX_BLEND_ALPHA
    mist.lit = True
    mist.asset_ref = "bank:water_mist{cold:true}"
    mist.color_start = Vec3(0.78, 0.88, 0.98)
    mist.color_end = Vec3(0.65, 0.78, 0.92)
    mist.emissive_boost = Float32(0.5)
    mist.size_start = Float32(0.95)
    mist.size_end = Float32(1.45)
    mist.alpha_start = Float32(0.30)
    mist.alpha_end = Float32(0.0)
    mist.lifetime = Float32(3.5)
    t.elements.append(mist^)

    return t^


def vfx_preset_by_name(name: String) -> EffectTree:
    """Returns one of the 10 built-in executable `.flvfx` seed presets (defaults to `fireball`)."""
    if name == "fireball": return _preset_fireball()
    if name == "fire_tornado": return _preset_fire_tornado()
    if name == "arcane_slash": return _preset_arcane_slash()
    if name == "lightning_strike": return _preset_lightning_strike()
    if name == "healing_aura": return _preset_healing_aura()
    if name == "ground_slam": return _preset_ground_slam()
    if name == "poison_cloud": return _preset_poison_cloud()
    if name == "portal_vortex": return _preset_portal_vortex()
    if name == "shield_impact": return _preset_shield_impact()
    if name == "snow_ambience": return _preset_snow_ambience()
    return _preset_fireball()


# ---------------------------------------------------------------------------
# Structural Effect-Tree Recombination (arXiv:2612.03822 Sec. 3.3)
# ---------------------------------------------------------------------------

def _splitmix64(mut state: UInt64) -> UInt64:
    state += UInt64(0x9E3779B97F4A7C15)
    var z = state
    z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> UInt64(31))


def recombine_effect_trees(
    base: EffectTree,
    donor: EffectTree,
    seed: UInt64 = UInt64(1),
    bank: VfxAssetBank = VfxAssetBank(),
) -> Tuple[EffectTree, VfxDegradationReport]:
    """Structurally recombines `base` (keeps main silhouette & timing) with secondary elements
    and color/light/screen accents from `donor`, returning `(composite, degradation_report)`."""
    var rng = seed if seed != UInt64(0) else UInt64(0xA5A55A5A12345678)
    var out = EffectTree(
        name=base.name + "_x_" + donor.name,
        category=base.category,
        duration_sec=base.duration_sec,
        loop=base.loop,
        scale_m=base.scale_m,
    )

    var kept_ids = List[String]()
    var main_id = String("")

    # 1. Keep base's main_form (and primary support if base has only 1 element)
    for i in range(len(base.elements)):
        ref el = base.elements[i]
        var keep = el.role == VFX_ROLE_MAIN_FORM or len(base.elements) == 1
        if keep:
            var cpy = el.copy()
            # Optionally cross-pollinate donor's main_form secondary color tint
            if len(donor.elements) > 0 and (_splitmix64(rng) & UInt64(1)) == UInt64(1):
                var d_col = donor.elements[0].color_start
                cpy.color_end = cpy.color_end * Float32(0.55) + d_col * Float32(0.45)
            if main_id.byte_length() == 0:
                main_id = cpy.id
            kept_ids.append(cpy.id)
            out.elements.append(cpy^)

    if len(out.elements) == 0 and len(base.elements) > 0:
        var first = base.elements[0].copy()
        main_id = first.id
        kept_ids.append(first.id)
        out.elements.append(first^)

    # Also keep one non-main base element when base has >= 3 elements so identity stays anchored
    for i in range(len(base.elements)):
        ref el = base.elements[i]
        if el.role != VFX_ROLE_MAIN_FORM and len(out.elements) < 2:
            var cpy = el.copy()
            kept_ids.append(cpy.id)
            out.elements.append(cpy^)

    # Preserve base relations whose endpoints were both kept
    for ri in range(len(base.relations)):
        ref r = base.relations[ri]
        if out.find_element(r.src_id) >= 0 and out.find_element(r.dst_id) >= 0:
            out.relations.append(r.copy())

    # 2. Graft donor non-main elements (support, trail, detail, light, decal, screen)
    var dur_scale = out.duration_sec / max(Float32(0.1), donor.duration_sec)
    var grafted = 0
    for i in range(len(donor.elements)):
        ref del_el = donor.elements[i]
        if del_el.role == VFX_ROLE_MAIN_FORM and len(donor.elements) > 1:
            continue
        var cpy = del_el.copy()
        var new_id = "donor_" + cpy.id
        if out.find_element(new_id) >= 0:
            new_id = new_id + "_" + String(i)
        cpy.id = new_id

        # Retime donor envelope onto base's duration
        cpy.envelope.t_start = min(out.duration_sec * Float32(0.5), cpy.envelope.t_start * dur_scale)
        cpy.envelope.d_appear = max(Float32(0.02), cpy.envelope.d_appear * dur_scale)
        cpy.envelope.d_climax = max(Float32(0.05), cpy.envelope.d_climax * dur_scale)
        cpy.envelope.d_sustain = max(Float32(0.05), cpy.envelope.d_sustain * dur_scale)
        cpy.envelope.d_dissipate = max(Float32(0.05), cpy.envelope.d_dissipate * dur_scale)
        var end_t = cpy.envelope.end_time()
        if end_t > out.duration_sec:
            var shrink = (out.duration_sec - cpy.envelope.t_start) / max(Float32(0.05), cpy.envelope.total_duration())
            cpy.envelope.d_appear *= shrink
            cpy.envelope.d_climax *= shrink
            cpy.envelope.d_sustain *= shrink
            cpy.envelope.d_dissipate *= shrink

        var grafted_id = cpy.id
        var grafted_role = cpy.role
        var grafted_carrier = cpy.carrier
        var grafted_kind = cpy.kind
        out.elements.append(cpy^)
        grafted += 1

        if main_id.byte_length() > 0:
            if grafted_role == VFX_ROLE_LIGHT_SOURCE or grafted_carrier == VFX_CARRIER_LIGHT:
                out.relations.append(VfxRelation(grafted_id, main_id, VFX_REL_ILLUMINATES))
            elif grafted_kind == VFX_KIND_SCREEN or grafted_carrier == VFX_CARRIER_SCREEN or grafted_role == VFX_ROLE_EVENT_BURST:
                out.relations.append(VfxRelation(main_id, grafted_id, VFX_REL_TRIGGERS))
            else:
                out.relations.append(VfxRelation(main_id, grafted_id, VFX_REL_EMITS))

    # Fallback if donor had only 1 element (its main_form)
    if grafted == 0 and len(donor.elements) > 0:
        var cpy = donor.elements[0].copy()
        var updated_id = "donor_" + cpy.id
        cpy.id = updated_id^
        cpy.role = VFX_ROLE_SUPPORT_FORM
        var gid = cpy.id
        out.elements.append(cpy^)
        if main_id.byte_length() > 0:
            out.relations.append(VfxRelation(main_id, gid, VFX_REL_EMITS))

    # 3. Verify executability at mid-climax via deterministic Flint executor
    var sample_t = out.duration_sec * Float32(0.35)
    var compiled = execute_effect_tree(out, sample_t, Vec3(), Quat.identity(), bank)
    var rep = compiled.report.copy()
    return (out^, rep^)
