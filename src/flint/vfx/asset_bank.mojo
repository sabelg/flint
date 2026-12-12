"""Semantic Path-Free VFX Asset Bank (`flint.vfx.asset_bank`).

Resolves semantic asset references of the form `bank:<class>{attr:val}` (from arXiv:2612.03822 Sec. 3.2/S1)
onto Flint's native GPU particle archetypes, flags, and bindless texture/decal slots without brittle file paths.
"""
from std.collections import List

from flint.render.aaa_gpu_particles import (
    PARTICLE_DRIFT_SMOKE,
    PARTICLE_EXHAUST_PLASMA,
    PARTICLE_FLAG_ADDITIVE,
    PARTICLE_FLAG_LIT,
    PARTICLE_FLAG_STRETCH,
    PARTICLE_GENERIC,
    PARTICLE_SPARK_STREAK,
    PARTICLE_WATER_SPRAY,
)
from flint.render.material_graph import BINDLESS_SLOT_NONE


struct ResolvedVfxAsset(Copyable, Movable):
    var found: Bool
    var asset_class: String
    var particle_archetype: UInt32
    var particle_flags: UInt32
    var decal_slot: UInt16
    var size_scale: Float32

    def __init__(
        out self,
        found: Bool = True,
        asset_class: String = "glow_point",
        particle_archetype: UInt32 = PARTICLE_GENERIC,
        particle_flags: UInt32 = PARTICLE_FLAG_ADDITIVE,
        decal_slot: UInt16 = BINDLESS_SLOT_NONE,
        size_scale: Float32 = 1.0,
    ):
        self.found = found
        self.asset_class = asset_class
        self.particle_archetype = particle_archetype
        self.particle_flags = particle_flags
        self.decal_slot = decal_slot
        self.size_scale = size_scale

    def __init__(out self, *, copy: Self):
        self.found = copy.found
        self.asset_class = copy.asset_class
        self.particle_archetype = copy.particle_archetype
        self.particle_flags = copy.particle_flags
        self.decal_slot = copy.decal_slot
        self.size_scale = copy.size_scale


def _parse_asset_class(ref_str: String) -> String:
    """Extracts `<class>` from `bank:<class>{...}` or bare `<class>`."""
    var s = ref_str
    if s.startswith("bank:"):
        var trimmed = String(s[byte=5:])
        s = trimmed^
    var sb = s.as_bytes()
    for i in range(len(sb)):
        if sb[i] == 123 or sb[i] == 35:  # '{' or '#'
            return String(s[byte=0:i])
    return s


struct VfxAssetBank(Copyable, Movable):
    """Registry mapping semantic asset classes (`glow_point`, `spark_streak`, `smoke_puff`, etc.)
    to concrete Flint GPU particle archetypes, flags, and texture/decal slots."""
    var entries: List[ResolvedVfxAsset]

    def __init__(out self):
        self.entries = List[ResolvedVfxAsset]()
        self._register_defaults()

    def __init__(out self, *, copy: Self):
        self.entries = copy.entries.copy()

    def _register_defaults(mut self):
        self.register_class("glow_point", PARTICLE_GENERIC, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.0))
        self.register_class("spark_streak", PARTICLE_SPARK_STREAK, PARTICLE_FLAG_ADDITIVE | PARTICLE_FLAG_STRETCH, BINDLESS_SLOT_NONE, Float32(1.0))
        self.register_class("ember", PARTICLE_SPARK_STREAK, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(0.75))
        self.register_class("flame_plume", PARTICLE_EXHAUST_PLASMA, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.25))
        self.register_class("plasma_core", PARTICLE_EXHAUST_PLASMA, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.15))
        self.register_class("smoke_puff", PARTICLE_DRIFT_SMOKE, PARTICLE_FLAG_LIT, BINDLESS_SLOT_NONE, Float32(1.40))
        self.register_class("dust_cloud", PARTICLE_DRIFT_SMOKE, PARTICLE_FLAG_LIT, BINDLESS_SLOT_NONE, Float32(1.20))
        self.register_class("water_mist", PARTICLE_WATER_SPRAY, PARTICLE_FLAG_LIT, BINDLESS_SLOT_NONE, Float32(1.10))
        self.register_class("snow_flake", PARTICLE_GENERIC, PARTICLE_FLAG_LIT, BINDLESS_SLOT_NONE, Float32(0.65))
        self.register_class("slash_arc", PARTICLE_SPARK_STREAK, PARTICLE_FLAG_ADDITIVE | PARTICLE_FLAG_STRETCH, BINDLESS_SLOT_NONE, Float32(1.50))
        self.register_class("bolt_strip", PARTICLE_SPARK_STREAK, PARTICLE_FLAG_ADDITIVE | PARTICLE_FLAG_STRETCH, BINDLESS_SLOT_NONE, Float32(1.20))
        self.register_class("shockwave_ring", PARTICLE_GENERIC, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.60))
        self.register_class("rune_ring", PARTICLE_GENERIC, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.40))
        self.register_class("scorch_decal", PARTICLE_GENERIC, UInt32(0), BINDLESS_SLOT_NONE, Float32(1.0))

    def register_class(
        mut self,
        asset_class: String,
        archetype: UInt32,
        flags: UInt32,
        decal_slot: UInt16 = BINDLESS_SLOT_NONE,
        size_scale: Float32 = 1.0,
    ):
        for i in range(len(self.entries)):
            if self.entries[i].asset_class == asset_class:
                self.entries[i] = ResolvedVfxAsset(True, asset_class, archetype, flags, decal_slot, size_scale)
                return
        self.entries.append(ResolvedVfxAsset(True, asset_class, archetype, flags, decal_slot, size_scale))

    def resolve(self, ref_str: String) -> ResolvedVfxAsset:
        var cls = _parse_asset_class(ref_str)
        for i in range(len(self.entries)):
            if self.entries[i].asset_class == cls:
                return self.entries[i].copy()
        return ResolvedVfxAsset(False, cls, PARTICLE_GENERIC, PARTICLE_FLAG_ADDITIVE, BINDLESS_SLOT_NONE, Float32(1.0))
