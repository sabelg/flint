"""Closed-Vocabulary `.flvfx` Executable Effect Tree Schema & Validator (`flint.vfx.effect_tree`).

100% Pure Mojo 1.2 implementation of the Effect Tree representation from
*3AGameFactory-VFX: Recovering Executable Effect Trees from Text and Video* (arXiv:2612.03822):
  - `VfxEnvelope`: 4-phase temporal envelope `tau = (t_start, d_appear, d_climax, d_sustain, d_dissipate)`
    with 7 closed-vocabulary easing curves computing exact piecewise intensity `w_i(t)` (Eq. 2).
  - `VfxElement`: closed-vocabulary `kind`, `role`, `anchor`, `spawn_topology`, `spawn_rate`,
    `motion_blocks`, `carrier`, `blend`, `lighting`, appearance techniques, and path-free semantic
    asset reference (`bank:class{attr:val}`).
  - `VfxRelation`: 6 typed inter-element relations (`emits`, `triggers`, `spawns`, `conforms`,
    `samples`, `illuminates`).
  - `EffectTree`: `.flvfx` JSON serialization/parsing + strict closed-vocabulary `validate_effect_tree`.
"""
from std.collections import List
from std.math import abs, isfinite, max, min, sin

from flint.assets.json import JsonDocument, parse_json
from flint.assets.json_write import json_quote
from flint.core.math import Vec3

# Element kinds (5)
comptime VFX_KIND_PARTICLE: Int = 0
comptime VFX_KIND_PARTICLE_STRIP: Int = 1
comptime VFX_KIND_MESH: Int = 2
comptime VFX_KIND_SPAWN_MACHINE: Int = 3
comptime VFX_KIND_SCREEN: Int = 4

# Element roles (8)
comptime VFX_ROLE_MAIN_FORM: Int = 0
comptime VFX_ROLE_SUPPORT_FORM: Int = 1
comptime VFX_ROLE_TRAIL: Int = 2
comptime VFX_ROLE_DETAIL: Int = 3
comptime VFX_ROLE_AMBIENT: Int = 4
comptime VFX_ROLE_EVENT_BURST: Int = 5
comptime VFX_ROLE_LIGHT_SOURCE: Int = 6
comptime VFX_ROLE_ENVIRONMENT: Int = 7

# Character body anchors (8)
comptime VFX_ANCHOR_NONE: Int = 0
comptime VFX_ANCHOR_ROOT: Int = 1
comptime VFX_ANCHOR_CHEST: Int = 2
comptime VFX_ANCHOR_HEAD: Int = 3
comptime VFX_ANCHOR_HAND_L: Int = 4
comptime VFX_ANCHOR_HAND_R: Int = 5
comptime VFX_ANCHOR_FEET: Int = 6
comptime VFX_ANCHOR_ORBIT_BODY: Int = 7

# Phase envelope easing curves (7)
comptime VFX_CURVE_CONSTANT: Int = 0
comptime VFX_CURVE_LINEAR_UP: Int = 1
comptime VFX_CURVE_LINEAR_DOWN: Int = 2
comptime VFX_CURVE_EASE_IN: Int = 3
comptime VFX_CURVE_EASE_OUT: Int = 4
comptime VFX_CURVE_PULSE: Int = 5
comptime VFX_CURVE_FLICKER: Int = 6

# Spawn topologies (core subset of Appendix S1 19 topologies)
comptime VFX_SPAWN_SINGLE: Int = 0
comptime VFX_SPAWN_SPHERE: Int = 1
comptime VFX_SPAWN_HEMISPHERE: Int = 2
comptime VFX_SPAWN_ARC_CIRCLE: Int = 3
comptime VFX_SPAWN_RING_STACK: Int = 4
comptime VFX_SPAWN_BOX: Int = 5
comptime VFX_SPAWN_CYLINDER: Int = 6
comptime VFX_SPAWN_TORUS: Int = 7
comptime VFX_SPAWN_CONE: Int = 8
comptime VFX_SPAWN_LINE: Int = 9
comptime VFX_SPAWN_MESH_SURFACE: Int = 10
comptime VFX_SPAWN_SKINNED_SURFACE: Int = 11

# Spawn rate modes (6)
comptime VFX_RATE_BURST: Int = 0
comptime VFX_RATE_CONSTANT: Int = 1
comptime VFX_RATE_EVENT_DRIVEN: Int = 2
comptime VFX_RATE_PER_UNIT: Int = 3
comptime VFX_RATE_VARIABLE: Int = 4
comptime VFX_RATE_PERIODIC_BURST: Int = 5

# Carrier topologies
comptime VFX_CARRIER_BILLBOARD: Int = 0
comptime VFX_CARRIER_MESH: Int = 1
comptime VFX_CARRIER_STRIP: Int = 2
comptime VFX_CARRIER_LIGHT: Int = 3
comptime VFX_CARRIER_DECAL: Int = 4
comptime VFX_CARRIER_VOLUME: Int = 5
comptime VFX_CARRIER_SCREEN: Int = 6

# Blend modes (5)
comptime VFX_BLEND_ADDITIVE: Int = 0
comptime VFX_BLEND_ALPHA: Int = 1
comptime VFX_BLEND_MASKED: Int = 2
comptime VFX_BLEND_ALPHA_COMPOSITE: Int = 3
comptime VFX_BLEND_OPAQUE: Int = 4

# Relation types (6)
comptime VFX_REL_EMITS: Int = 0
comptime VFX_REL_TRIGGERS: Int = 1
comptime VFX_REL_SPAWNS: Int = 2
comptime VFX_REL_CONFORMS: Int = 3
comptime VFX_REL_SAMPLES: Int = 4
comptime VFX_REL_ILLUMINATES: Int = 5


# ---------------------------------------------------------------------------
# String <-> Closed-Vocabulary Enum Mappers
# ---------------------------------------------------------------------------

def vfx_kind_from_name(s: String) -> Int:
    if s == "particle": return VFX_KIND_PARTICLE
    if s == "particle_strip": return VFX_KIND_PARTICLE_STRIP
    if s == "mesh": return VFX_KIND_MESH
    if s == "spawn_machine": return VFX_KIND_SPAWN_MACHINE
    if s == "screen": return VFX_KIND_SCREEN
    return -1


def vfx_kind_name(k: Int) -> String:
    if k == VFX_KIND_PARTICLE: return "particle"
    if k == VFX_KIND_PARTICLE_STRIP: return "particle_strip"
    if k == VFX_KIND_MESH: return "mesh"
    if k == VFX_KIND_SPAWN_MACHINE: return "spawn_machine"
    if k == VFX_KIND_SCREEN: return "screen"
    return "unknown"


def vfx_role_from_name(s: String) -> Int:
    if s == "main_form": return VFX_ROLE_MAIN_FORM
    if s == "support_form": return VFX_ROLE_SUPPORT_FORM
    if s == "trail": return VFX_ROLE_TRAIL
    if s == "detail": return VFX_ROLE_DETAIL
    if s == "ambient": return VFX_ROLE_AMBIENT
    if s == "event_burst": return VFX_ROLE_EVENT_BURST
    if s == "light_source": return VFX_ROLE_LIGHT_SOURCE
    if s == "environment": return VFX_ROLE_ENVIRONMENT
    return -1


def vfx_role_name(r: Int) -> String:
    if r == VFX_ROLE_MAIN_FORM: return "main_form"
    if r == VFX_ROLE_SUPPORT_FORM: return "support_form"
    if r == VFX_ROLE_TRAIL: return "trail"
    if r == VFX_ROLE_DETAIL: return "detail"
    if r == VFX_ROLE_AMBIENT: return "ambient"
    if r == VFX_ROLE_EVENT_BURST: return "event_burst"
    if r == VFX_ROLE_LIGHT_SOURCE: return "light_source"
    if r == VFX_ROLE_ENVIRONMENT: return "environment"
    return "unknown"


def vfx_anchor_from_name(s: String) -> Int:
    if s == "none" or s.byte_length() == 0: return VFX_ANCHOR_NONE
    if s == "root": return VFX_ANCHOR_ROOT
    if s == "chest": return VFX_ANCHOR_CHEST
    if s == "head": return VFX_ANCHOR_HEAD
    if s == "hand_l": return VFX_ANCHOR_HAND_L
    if s == "hand_r": return VFX_ANCHOR_HAND_R
    if s == "feet": return VFX_ANCHOR_FEET
    if s == "orbit_body": return VFX_ANCHOR_ORBIT_BODY
    return -1


def vfx_anchor_name(a: Int) -> String:
    if a == VFX_ANCHOR_NONE: return "none"
    if a == VFX_ANCHOR_ROOT: return "root"
    if a == VFX_ANCHOR_CHEST: return "chest"
    if a == VFX_ANCHOR_HEAD: return "head"
    if a == VFX_ANCHOR_HAND_L: return "hand_l"
    if a == VFX_ANCHOR_HAND_R: return "hand_r"
    if a == VFX_ANCHOR_FEET: return "feet"
    if a == VFX_ANCHOR_ORBIT_BODY: return "orbit_body"
    return "unknown"


def vfx_curve_from_name(s: String) -> Int:
    if s == "constant": return VFX_CURVE_CONSTANT
    if s == "linear_up": return VFX_CURVE_LINEAR_UP
    if s == "linear_down": return VFX_CURVE_LINEAR_DOWN
    if s == "ease_in": return VFX_CURVE_EASE_IN
    if s == "ease_out" or s.byte_length() == 0: return VFX_CURVE_EASE_OUT
    if s == "pulse": return VFX_CURVE_PULSE
    if s == "flicker": return VFX_CURVE_FLICKER
    return -1


def vfx_curve_name(c: Int) -> String:
    if c == VFX_CURVE_CONSTANT: return "constant"
    if c == VFX_CURVE_LINEAR_UP: return "linear_up"
    if c == VFX_CURVE_LINEAR_DOWN: return "linear_down"
    if c == VFX_CURVE_EASE_IN: return "ease_in"
    if c == VFX_CURVE_EASE_OUT: return "ease_out"
    if c == VFX_CURVE_PULSE: return "pulse"
    if c == VFX_CURVE_FLICKER: return "flicker"
    return "unknown"


def vfx_spawn_from_name(s: String) -> Int:
    if s == "single_placement": return VFX_SPAWN_SINGLE
    if s == "sphere" or s.byte_length() == 0: return VFX_SPAWN_SPHERE
    if s == "hemisphere": return VFX_SPAWN_HEMISPHERE
    if s == "arc_circle": return VFX_SPAWN_ARC_CIRCLE
    if s == "ring_stack": return VFX_SPAWN_RING_STACK
    if s == "box": return VFX_SPAWN_BOX
    if s == "cylinder": return VFX_SPAWN_CYLINDER
    if s == "torus": return VFX_SPAWN_TORUS
    if s == "cone": return VFX_SPAWN_CONE
    if s == "line": return VFX_SPAWN_LINE
    if s == "mesh_surface": return VFX_SPAWN_MESH_SURFACE
    if s == "skinned_surface": return VFX_SPAWN_SKINNED_SURFACE
    return -1


def vfx_spawn_name(t: Int) -> String:
    if t == VFX_SPAWN_SINGLE: return "single_placement"
    if t == VFX_SPAWN_SPHERE: return "sphere"
    if t == VFX_SPAWN_HEMISPHERE: return "hemisphere"
    if t == VFX_SPAWN_ARC_CIRCLE: return "arc_circle"
    if t == VFX_SPAWN_RING_STACK: return "ring_stack"
    if t == VFX_SPAWN_BOX: return "box"
    if t == VFX_SPAWN_CYLINDER: return "cylinder"
    if t == VFX_SPAWN_TORUS: return "torus"
    if t == VFX_SPAWN_CONE: return "cone"
    if t == VFX_SPAWN_LINE: return "line"
    if t == VFX_SPAWN_MESH_SURFACE: return "mesh_surface"
    if t == VFX_SPAWN_SKINNED_SURFACE: return "skinned_surface"
    return "unknown"


def vfx_rate_from_name(s: String) -> Int:
    if s == "burst": return VFX_RATE_BURST
    if s == "constant" or s.byte_length() == 0: return VFX_RATE_CONSTANT
    if s == "event_driven": return VFX_RATE_EVENT_DRIVEN
    if s == "per_unit": return VFX_RATE_PER_UNIT
    if s == "variable_rate": return VFX_RATE_VARIABLE
    if s == "periodic_burst": return VFX_RATE_PERIODIC_BURST
    return -1


def vfx_rate_name(r: Int) -> String:
    if r == VFX_RATE_BURST: return "burst"
    if r == VFX_RATE_CONSTANT: return "constant"
    if r == VFX_RATE_EVENT_DRIVEN: return "event_driven"
    if r == VFX_RATE_PER_UNIT: return "per_unit"
    if r == VFX_RATE_VARIABLE: return "variable_rate"
    if r == VFX_RATE_PERIODIC_BURST: return "periodic_burst"
    return "unknown"


def vfx_carrier_from_name(s: String) -> Int:
    if s == "billboard" or s.byte_length() == 0: return VFX_CARRIER_BILLBOARD
    if s == "mesh": return VFX_CARRIER_MESH
    if s == "strip": return VFX_CARRIER_STRIP
    if s == "light": return VFX_CARRIER_LIGHT
    if s == "decal": return VFX_CARRIER_DECAL
    if s == "volume": return VFX_CARRIER_VOLUME
    if s == "screen": return VFX_CARRIER_SCREEN
    return -1


def vfx_carrier_name(c: Int) -> String:
    if c == VFX_CARRIER_BILLBOARD: return "billboard"
    if c == VFX_CARRIER_MESH: return "mesh"
    if c == VFX_CARRIER_STRIP: return "strip"
    if c == VFX_CARRIER_LIGHT: return "light"
    if c == VFX_CARRIER_DECAL: return "decal"
    if c == VFX_CARRIER_VOLUME: return "volume"
    if c == VFX_CARRIER_SCREEN: return "screen"
    return "unknown"


def vfx_blend_from_name(s: String) -> Int:
    if s == "additive" or s.byte_length() == 0: return VFX_BLEND_ADDITIVE
    if s == "alpha": return VFX_BLEND_ALPHA
    if s == "masked": return VFX_BLEND_MASKED
    if s == "alpha_composite": return VFX_BLEND_ALPHA_COMPOSITE
    if s == "opaque": return VFX_BLEND_OPAQUE
    return -1


def vfx_blend_name(b: Int) -> String:
    if b == VFX_BLEND_ADDITIVE: return "additive"
    if b == VFX_BLEND_ALPHA: return "alpha"
    if b == VFX_BLEND_MASKED: return "masked"
    if b == VFX_BLEND_ALPHA_COMPOSITE: return "alpha_composite"
    if b == VFX_BLEND_OPAQUE: return "opaque"
    return "unknown"


def vfx_rel_from_name(s: String) -> Int:
    if s == "emits": return VFX_REL_EMITS
    if s == "triggers": return VFX_REL_TRIGGERS
    if s == "spawns": return VFX_REL_SPAWNS
    if s == "conforms": return VFX_REL_CONFORMS
    if s == "samples": return VFX_REL_SAMPLES
    if s == "illuminates": return VFX_REL_ILLUMINATES
    return -1


def vfx_rel_name(r: Int) -> String:
    if r == VFX_REL_EMITS: return "emits"
    if r == VFX_REL_TRIGGERS: return "triggers"
    if r == VFX_REL_SPAWNS: return "spawns"
    if r == VFX_REL_CONFORMS: return "conforms"
    if r == VFX_REL_SAMPLES: return "samples"
    if r == VFX_REL_ILLUMINATES: return "illuminates"
    return "unknown"


# ---------------------------------------------------------------------------
# Temporal Envelope (Eq. 2 of arXiv:2612.03822)
# ---------------------------------------------------------------------------

@always_inline
def _eval_gamma(curve: Int, u_in: Float32) -> Float32:
    var u = max(Float32(0.0), min(Float32(1.0), u_in))
    if curve == VFX_CURVE_CONSTANT:
        return Float32(1.0)
    if curve == VFX_CURVE_LINEAR_UP:
        return u
    if curve == VFX_CURVE_LINEAR_DOWN:
        return Float32(1.0) - u
    if curve == VFX_CURVE_EASE_IN:
        return u * u
    if curve == VFX_CURVE_EASE_OUT:
        var inv = Float32(1.0) - u
        return Float32(1.0) - inv * inv
    if curve == VFX_CURVE_PULSE:
        return sin(u * Float32(3.14159265))
    if curve == VFX_CURVE_FLICKER:
        return max(Float32(0.0), min(Float32(1.0), u * (Float32(0.75) + Float32(0.25) * sin(u * Float32(25.13274)))))
    return u


struct VfxEnvelope(Copyable, ImplicitlyCopyable, Movable):
    """4-phase temporal envelope `tau = (t_start, d_appear, d_climax, d_sustain, d_dissipate)`."""
    var t_start: Float32
    var d_appear: Float32
    var d_climax: Float32
    var d_sustain: Float32
    var d_dissipate: Float32
    var curve: Int

    def __init__(
        out self,
        t_start: Float32 = 0.0,
        d_appear: Float32 = 0.15,
        d_climax: Float32 = 0.35,
        d_sustain: Float32 = 0.60,
        d_dissipate: Float32 = 0.40,
        curve: Int = VFX_CURVE_EASE_OUT,
    ):
        self.t_start = max(Float32(0.0), t_start)
        self.d_appear = max(Float32(0.0), d_appear)
        self.d_climax = max(Float32(0.0), d_climax)
        self.d_sustain = max(Float32(0.0), d_sustain)
        self.d_dissipate = max(Float32(0.0), d_dissipate)
        self.curve = curve

    def total_duration(self) -> Float32:
        return self.d_appear + self.d_climax + self.d_sustain + self.d_dissipate

    def end_time(self) -> Float32:
        return self.t_start + self.total_duration()

    def evaluate(self, t: Float32) -> Float32:
        """Evaluates piecewise intensity `w_i(t) in [0, 1]` (Eq. 2 of arXiv:2612.03822)."""
        var t_end = self.end_time()
        if t < self.t_start or t >= t_end:
            return Float32(0.0)
        var t_app_end = self.t_start + self.d_appear
        var t_dis_start = t_end - self.d_dissipate
        if self.d_appear > Float32(1.0e-5) and t < t_app_end:
            return _eval_gamma(self.curve, (t - self.t_start) / self.d_appear)
        if t < t_dis_start:
            return Float32(1.0)
        if self.d_dissipate > Float32(1.0e-5):
            return _eval_gamma(self.curve, (t_end - t) / self.d_dissipate)
        return Float32(0.0)


# ---------------------------------------------------------------------------
# Effect Tree Nodes: Element, Relation & Root Tree
# ---------------------------------------------------------------------------

struct VfxElement(Copyable, Movable):
    """Single visible or screen-layer element inside an `EffectTree`."""
    var id: String
    var kind: Int
    var role: Int
    var anchor: Int
    var envelope: VfxEnvelope
    # Spawn pattern
    var spawn_topology: Int
    var spawn_rate_mode: Int
    var spawn_count: Int
    var spawn_radius: Float32
    var offset: Vec3
    # Motion
    var motion_techniques: List[String]
    var velocity: Vec3
    var velocity_spread: Float32
    var gravity_scale: Float32
    var drag: Float32
    var orbit_speed: Float32
    var turbulence_strength: Float32
    # Carrier & Appearance
    var carrier: Int
    var blend: Int
    var lit: Bool
    var asset_ref: String
    var appearance_techniques: List[String]
    var color_start: Vec3
    var color_end: Vec3
    var emissive_boost: Float32
    var size_start: Float32
    var size_end: Float32
    var alpha_start: Float32
    var alpha_end: Float32
    var lifetime: Float32
    var light_radius: Float32
    var screen_intensity: Float32

    def __init__(
        out self,
        id: String = "elem_0",
        kind: Int = VFX_KIND_PARTICLE,
        role: Int = VFX_ROLE_MAIN_FORM,
        anchor: Int = VFX_ANCHOR_NONE,
    ):
        self.id = id
        self.kind = kind
        self.role = role
        self.anchor = anchor
        self.envelope = VfxEnvelope()
        self.spawn_topology = VFX_SPAWN_SPHERE
        self.spawn_rate_mode = VFX_RATE_CONSTANT
        self.spawn_count = 32
        self.spawn_radius = Float32(0.25)
        self.offset = Vec3()
        self.motion_techniques = List[String]()
        self.velocity = Vec3(0.0, 2.0, 0.0)
        self.velocity_spread = Float32(1.5)
        self.gravity_scale = Float32(0.0)
        self.drag = Float32(1.0)
        self.orbit_speed = Float32(0.0)
        self.turbulence_strength = Float32(0.0)
        self.carrier = VFX_CARRIER_BILLBOARD
        self.blend = VFX_BLEND_ADDITIVE
        self.lit = False
        self.asset_ref = "bank:glow_point{edge:soft}"
        self.appearance_techniques = List[String]()
        self.color_start = Vec3(1.0, 0.65, 0.25)
        self.color_end = Vec3(0.8, 0.15, 0.05)
        self.emissive_boost = Float32(2.0)
        self.size_start = Float32(0.14)
        self.size_end = Float32(0.04)
        self.alpha_start = Float32(1.0)
        self.alpha_end = Float32(0.0)
        self.lifetime = Float32(0.75)
        self.light_radius = Float32(5.0)
        self.screen_intensity = Float32(0.5)

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.kind = copy.kind
        self.role = copy.role
        self.anchor = copy.anchor
        self.envelope = copy.envelope
        self.spawn_topology = copy.spawn_topology
        self.spawn_rate_mode = copy.spawn_rate_mode
        self.spawn_count = copy.spawn_count
        self.spawn_radius = copy.spawn_radius
        self.offset = copy.offset
        self.motion_techniques = copy.motion_techniques.copy()
        self.velocity = copy.velocity
        self.velocity_spread = copy.velocity_spread
        self.gravity_scale = copy.gravity_scale
        self.drag = copy.drag
        self.orbit_speed = copy.orbit_speed
        self.turbulence_strength = copy.turbulence_strength
        self.carrier = copy.carrier
        self.blend = copy.blend
        self.lit = copy.lit
        self.asset_ref = copy.asset_ref
        self.appearance_techniques = copy.appearance_techniques.copy()
        self.color_start = copy.color_start
        self.color_end = copy.color_end
        self.emissive_boost = copy.emissive_boost
        self.size_start = copy.size_start
        self.size_end = copy.size_end
        self.alpha_start = copy.alpha_start
        self.alpha_end = copy.alpha_end
        self.lifetime = copy.lifetime
        self.light_radius = copy.light_radius
        self.screen_intensity = copy.screen_intensity


struct VfxRelation(Copyable, Movable):
    var src_id: String
    var dst_id: String
    var rel_type: Int

    def __init__(out self, src_id: String = "", dst_id: String = "", rel_type: Int = VFX_REL_EMITS):
        self.src_id = src_id
        self.dst_id = dst_id
        self.rel_type = rel_type

    def __init__(out self, *, copy: Self):
        self.src_id = copy.src_id
        self.dst_id = copy.dst_id
        self.rel_type = copy.rel_type


struct EffectTree(Copyable, Movable):
    """Root closed-vocabulary `.flvfx` Effect Tree program."""
    var name: String
    var category: String
    var duration_sec: Float32
    var loop: Bool
    var scale_m: Float32
    var elements: List[VfxElement]
    var relations: List[VfxRelation]

    def __init__(
        out self,
        name: String = "Effect",
        category: String = "particles",
        duration_sec: Float32 = 3.0,
        loop: Bool = False,
        scale_m: Float32 = 1.0,
    ):
        self.name = name
        self.category = category
        self.duration_sec = max(Float32(0.05), duration_sec)
        self.loop = loop
        self.scale_m = max(Float32(0.01), scale_m)
        self.elements = List[VfxElement]()
        self.relations = List[VfxRelation]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.category = copy.category
        self.duration_sec = copy.duration_sec
        self.loop = copy.loop
        self.scale_m = copy.scale_m
        self.elements = copy.elements.copy()
        self.relations = copy.relations.copy()

    def find_element(self, id: String) -> Int:
        for i in range(len(self.elements)):
            if self.elements[i].id == id:
                return i
        return -1

    def to_json(self) -> String:
        def _v3(v: Vec3) -> String:
            return "[" + String(Float64(v.x)) + "," + String(Float64(v.y)) + "," + String(Float64(v.z)) + "]"

        def _slist(xs: List[String]) -> String:
            var out = String("[")
            for i in range(len(xs)):
                if i > 0: out += ","
                out += json_quote(xs[i])
            return out + "]"

        var elems = String("[")
        for i in range(len(self.elements)):
            if i > 0: elems += ","
            ref e = self.elements[i]
            elems += (
                '{"id":' + json_quote(e.id)
                + ',"kind":' + json_quote(vfx_kind_name(e.kind))
                + ',"role":' + json_quote(vfx_role_name(e.role))
                + ',"anchor":' + json_quote(vfx_anchor_name(e.anchor))
                + ',"envelope":{"t_start":' + String(Float64(e.envelope.t_start))
                + ',"d_appear":' + String(Float64(e.envelope.d_appear))
                + ',"d_climax":' + String(Float64(e.envelope.d_climax))
                + ',"d_sustain":' + String(Float64(e.envelope.d_sustain))
                + ',"d_dissipate":' + String(Float64(e.envelope.d_dissipate))
                + ',"curve":' + json_quote(vfx_curve_name(e.envelope.curve)) + "}"
                + ',"spawn":{"topology":' + json_quote(vfx_spawn_name(e.spawn_topology))
                + ',"rate":' + json_quote(vfx_rate_name(e.spawn_rate_mode))
                + ',"count":' + String(e.spawn_count)
                + ',"radius":' + String(Float64(e.spawn_radius))
                + ',"offset":' + _v3(e.offset) + "}"
                + ',"motion":{"techniques":' + _slist(e.motion_techniques)
                + ',"velocity":' + _v3(e.velocity)
                + ',"spread":' + String(Float64(e.velocity_spread))
                + ',"gravity_scale":' + String(Float64(e.gravity_scale))
                + ',"drag":' + String(Float64(e.drag))
                + ',"orbit_speed":' + String(Float64(e.orbit_speed))
                + ',"turbulence":' + String(Float64(e.turbulence_strength)) + "}"
                + ',"carrier":{"topology":' + json_quote(vfx_carrier_name(e.carrier))
                + ',"blend":' + json_quote(vfx_blend_name(e.blend))
                + ',"lit":' + ("true" if e.lit else "false")
                + ',"asset":' + json_quote(e.asset_ref)
                + ',"techniques":' + _slist(e.appearance_techniques)
                + ',"color_start":' + _v3(e.color_start)
                + ',"color_end":' + _v3(e.color_end)
                + ',"emissive_boost":' + String(Float64(e.emissive_boost))
                + ',"size_start":' + String(Float64(e.size_start))
                + ',"size_end":' + String(Float64(e.size_end))
                + ',"alpha_start":' + String(Float64(e.alpha_start))
                + ',"alpha_end":' + String(Float64(e.alpha_end))
                + ',"lifetime":' + String(Float64(e.lifetime))
                + ',"light_radius":' + String(Float64(e.light_radius))
                + ',"screen_intensity":' + String(Float64(e.screen_intensity)) + "}}"
            )
        elems += "]"

        var rels = String("[")
        for i in range(len(self.relations)):
            if i > 0: rels += ","
            ref r = self.relations[i]
            rels += (
                '{"src":' + json_quote(r.src_id)
                + ',"dst":' + json_quote(r.dst_id)
                + ',"type":' + json_quote(vfx_rel_name(r.rel_type)) + "}"
            )
        rels += "]"

        return (
            '{"format":"flvfx","version":1,"name":' + json_quote(self.name)
            + ',"category":' + json_quote(self.category)
            + ',"duration_sec":' + String(Float64(self.duration_sec))
            + ',"loop":' + ("true" if self.loop else "false")
            + ',"scale_m":' + String(Float64(self.scale_m))
            + ',"elements":' + elems
            + ',"relations":' + rels + "}"
        )

    @staticmethod
    def from_json(json_str: String) raises -> Self:
        def _rv3(d: JsonDocument, n: Int, fb: Vec3) -> Vec3:
            if n < 0 or d.array_size(n) < 3:
                return fb
            return Vec3(
                Float32(d.number(d.at(n, 0), Float64(fb.x))),
                Float32(d.number(d.at(n, 1), Float64(fb.y))),
                Float32(d.number(d.at(n, 2), Float64(fb.z))),
            )

        var sb = json_str.as_bytes()
        var buf = List[UInt8](capacity=len(sb))
        for i in range(len(sb)):
            buf.append(sb[i])
        var doc = parse_json(buf)
        if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
            raise Error("EffectTree: malformed .flvfx JSON")

        var out = Self(
            doc.text(doc.object_get(doc.root, "name"), "Effect"),
            doc.text(doc.object_get(doc.root, "category"), "particles"),
            Float32(doc.number(doc.object_get(doc.root, "duration_sec"), 3.0)),
            doc.boolean(doc.object_get(doc.root, "loop"), False),
            Float32(doc.number(doc.object_get(doc.root, "scale_m"), 1.0)),
        )
        var earr = doc.object_get(doc.root, "elements")
        if earr >= 0 and doc.nodes[earr].kind == 4:
            for ei in range(doc.array_size(earr)):
                var en = doc.at(earr, ei)
                if en < 0 or doc.nodes[en].kind != 5:
                    continue
                var el = VfxElement(
                    doc.text(doc.object_get(en, "id"), "elem_" + String(ei)),
                    vfx_kind_from_name(doc.text(doc.object_get(en, "kind"), "particle")),
                    vfx_role_from_name(doc.text(doc.object_get(en, "role"), "main_form")),
                    vfx_anchor_from_name(doc.text(doc.object_get(en, "anchor"), "none")),
                )
                var env = doc.object_get(en, "envelope")
                if env >= 0:
                    el.envelope = VfxEnvelope(
                        Float32(doc.number(doc.object_get(env, "t_start"), 0.0)),
                        Float32(doc.number(doc.object_get(env, "d_appear"), 0.15)),
                        Float32(doc.number(doc.object_get(env, "d_climax"), 0.35)),
                        Float32(doc.number(doc.object_get(env, "d_sustain"), 0.60)),
                        Float32(doc.number(doc.object_get(env, "d_dissipate"), 0.40)),
                        vfx_curve_from_name(doc.text(doc.object_get(env, "curve"), "ease_out")),
                    )
                var sp = doc.object_get(en, "spawn")
                if sp >= 0:
                    el.spawn_topology = vfx_spawn_from_name(doc.text(doc.object_get(sp, "topology"), "sphere"))
                    el.spawn_rate_mode = vfx_rate_from_name(doc.text(doc.object_get(sp, "rate"), "constant"))
                    el.spawn_count = max(1, doc.integer(doc.object_get(sp, "count"), 32))
                    el.spawn_radius = max(Float32(0.0), Float32(doc.number(doc.object_get(sp, "radius"), 0.25)))
                    el.offset = _rv3(doc, doc.object_get(sp, "offset"), Vec3())
                var mo = doc.object_get(en, "motion")
                if mo >= 0:
                    var mt = doc.object_get(mo, "techniques")
                    if mt >= 0 and doc.nodes[mt].kind == 4:
                        for ti in range(doc.array_size(mt)):
                            el.motion_techniques.append(doc.text(doc.at(mt, ti), ""))
                    el.velocity = _rv3(doc, doc.object_get(mo, "velocity"), Vec3(0.0, 2.0, 0.0))
                    el.velocity_spread = Float32(doc.number(doc.object_get(mo, "spread"), 1.5))
                    el.gravity_scale = Float32(doc.number(doc.object_get(mo, "gravity_scale"), 0.0))
                    el.drag = Float32(doc.number(doc.object_get(mo, "drag"), 1.0))
                    el.orbit_speed = Float32(doc.number(doc.object_get(mo, "orbit_speed"), 0.0))
                    el.turbulence_strength = Float32(doc.number(doc.object_get(mo, "turbulence"), 0.0))
                var ca = doc.object_get(en, "carrier")
                if ca >= 0:
                    el.carrier = vfx_carrier_from_name(doc.text(doc.object_get(ca, "topology"), "billboard"))
                    el.blend = vfx_blend_from_name(doc.text(doc.object_get(ca, "blend"), "additive"))
                    el.lit = doc.boolean(doc.object_get(ca, "lit"), False)
                    el.asset_ref = doc.text(doc.object_get(ca, "asset"), "bank:glow_point{edge:soft}")
                    var at = doc.object_get(ca, "techniques")
                    if at >= 0 and doc.nodes[at].kind == 4:
                        for ti in range(doc.array_size(at)):
                            el.appearance_techniques.append(doc.text(doc.at(at, ti), ""))
                    el.color_start = _rv3(doc, doc.object_get(ca, "color_start"), Vec3(1.0, 0.65, 0.25))
                    el.color_end = _rv3(doc, doc.object_get(ca, "color_end"), Vec3(0.8, 0.15, 0.05))
                    el.emissive_boost = Float32(doc.number(doc.object_get(ca, "emissive_boost"), 2.0))
                    el.size_start = Float32(doc.number(doc.object_get(ca, "size_start"), 0.14))
                    el.size_end = Float32(doc.number(doc.object_get(ca, "size_end"), 0.04))
                    el.alpha_start = Float32(doc.number(doc.object_get(ca, "alpha_start"), 1.0))
                    el.alpha_end = Float32(doc.number(doc.object_get(ca, "alpha_end"), 0.0))
                    el.lifetime = max(Float32(0.02), Float32(doc.number(doc.object_get(ca, "lifetime"), 0.75)))
                    el.light_radius = max(Float32(0.1), Float32(doc.number(doc.object_get(ca, "light_radius"), 5.0)))
                    el.screen_intensity = Float32(doc.number(doc.object_get(ca, "screen_intensity"), 0.5))
                out.elements.append(el^)
        var rarr = doc.object_get(doc.root, "relations")
        if rarr >= 0 and doc.nodes[rarr].kind == 4:
            for ri in range(doc.array_size(rarr)):
                var rn = doc.at(rarr, ri)
                if rn < 0 or doc.nodes[rn].kind != 5:
                    continue
                out.relations.append(
                    VfxRelation(
                        doc.text(doc.object_get(rn, "src"), ""),
                        doc.text(doc.object_get(rn, "dst"), ""),
                        vfx_rel_from_name(doc.text(doc.object_get(rn, "type"), "emits")),
                    )
                )
        return out^


struct VfxValidationResult(Copyable, Movable):
    var valid: Bool
    var errors: List[String]

    def __init__(out self):
        self.valid = True
        self.errors = List[String]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.errors = copy.errors.copy()


def validate_effect_tree(tree: EffectTree) -> VfxValidationResult:
    """Closed-vocabulary schema validator rejecting invalid enum IDs, bad relations, or NaN fields."""
    var res = VfxValidationResult()
    if len(tree.elements) == 0:
        res.errors.append("effect tree must contain at least one element")
    if not isfinite(tree.duration_sec) or tree.duration_sec <= Float32(0.0):
        res.errors.append("duration_sec must be finite and positive")

    for i in range(len(tree.elements)):
        ref e = tree.elements[i]
        if e.id.byte_length() == 0:
            res.errors.append("element[" + String(i) + "] missing id")
        if e.kind < 0 or e.kind > VFX_KIND_SCREEN:
            res.errors.append("element '" + e.id + "' invalid kind enum")
        if e.role < 0 or e.role > VFX_ROLE_ENVIRONMENT:
            res.errors.append("element '" + e.id + "' invalid role enum")
        if e.anchor < 0 or e.anchor > VFX_ANCHOR_ORBIT_BODY:
            res.errors.append("element '" + e.id + "' invalid anchor enum")
        if e.envelope.curve < 0 or e.envelope.curve > VFX_CURVE_FLICKER:
            res.errors.append("element '" + e.id + "' invalid envelope curve enum")
        if e.spawn_topology < 0 or e.spawn_topology > VFX_SPAWN_SKINNED_SURFACE:
            res.errors.append("element '" + e.id + "' invalid spawn topology enum")
        if e.spawn_rate_mode < 0 or e.spawn_rate_mode > VFX_RATE_PERIODIC_BURST:
            res.errors.append("element '" + e.id + "' invalid spawn rate enum")
        if e.carrier < 0 or e.carrier > VFX_CARRIER_SCREEN:
            res.errors.append("element '" + e.id + "' invalid carrier topology enum")
        if e.blend < 0 or e.blend > VFX_BLEND_OPAQUE:
            res.errors.append("element '" + e.id + "' invalid blend mode enum")

    for ri in range(len(tree.relations)):
        ref r = tree.relations[ri]
        if r.rel_type < 0 or r.rel_type > VFX_REL_ILLUMINATES:
            res.errors.append("relation[" + String(ri) + "] invalid relation type enum")
        if tree.find_element(r.src_id) < 0:
            res.errors.append("relation[" + String(ri) + "] unknown src '" + r.src_id + "'")
        if tree.find_element(r.dst_id) < 0:
            res.errors.append("relation[" + String(ri) + "] unknown dst '" + r.dst_id + "'")

    res.valid = len(res.errors) == 0
    return res^
