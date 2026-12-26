"""Meter-based controls for the Alder Pass natural-light take."""
from flint.assets.json import parse_json
from flint.platform.os import read_bytes

struct LandscapeRecipe(Copyable, ImplicitlyCopyable, Movable):
    var ridge_height_m: Float32
    var valley_width_m: Float32
    var canopy_scale: Float32
    var mist_height_m: Float32
    var moss_growth_years: Float32
    var seed: UInt32

    def __init__(out self, ridge_height_m: Float32 = 0, valley_width_m: Float32 = 0, canopy_scale: Float32 = 1,
                 mist_height_m: Float32 = 0, moss_growth_years: Float32 = 12, seed: UInt32 = 184):
        self.ridge_height_m=ridge_height_m
        self.valley_width_m=valley_width_m
        self.canopy_scale=canopy_scale
        self.mist_height_m=mist_height_m
        self.moss_growth_years=moss_growth_years
        self.seed=seed

def read_landscape(path: String) raises -> LandscapeRecipe:
    var doc=parse_json(read_bytes(path))
    if not doc.valid or doc.nodes[doc.root].kind!=5: raise Error("Expected a landscape recipe object")
    var r=doc.root
    return LandscapeRecipe(
        Float32(doc.number(doc.object_get(r,"ridge_height_m"),0)),
        Float32(doc.number(doc.object_get(r,"valley_width_m"),0)),
        Float32(doc.number(doc.object_get(r,"canopy_scale"),1)),
        Float32(doc.number(doc.object_get(r,"mist_height_m"),0)),
        Float32(doc.number(doc.object_get(r,"moss_growth_years"),12)),
        UInt32(doc.integer(doc.object_get(r,"seed"),184)))
