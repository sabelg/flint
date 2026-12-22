"""Tileable surface maps for the diesel castings, hoses and electrical parts."""
from std.math import cos, sin
from flint.core.math import Vec3
from flint.procedural.textures import TexCanvas, mat_pbr
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D

comptime TURN: Float32 = 6.283185307

def grain(x: Int, y: Int) -> Float32:
    var bits = UInt32(x) * UInt32(0x27D4EB2D) + UInt32(y) * UInt32(0x165667B1)
    bits ^= bits >> 15
    bits *= UInt32(0x85EBCA6B)
    return Float32((bits ^ (bits >> 13)) & 255) / 255

def grey(value: Float32) -> UInt32:
    return UInt32(0xFF000000) | (UInt32(Int(value)) * UInt32(0x010101))

struct FinishMap(Movable):
    var color_slot: Int
    var normal_slot: Int

    def __init__(out self, mut stage: Stage3D, surface: TexCanvas, strength: Float32):
        self.color_slot = surface.upload_albedo(stage)
        self.normal_slot = surface.height_to_normal(strength).upload_normal(stage)

    def material(self, color: Vec3, roughness: Float32, metal: Float32,
                 along_u: Float32 = 1, along_v: Float32 = 1) -> StageMaterial:
        var result = mat_pbr(color, roughness, metal, albedo_tex=self.color_slot, normal_tex=self.normal_slot)
        result.asset.uv_scale_x = along_u
        result.asset.uv_scale_y = along_v
        return result^

def cast_grain() -> TexCanvas:
    var out = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var fine = grain(x,y)
            var neighbor = grain((x+1)%64,y) + grain(x,(y+1)%64)
            var pore = max(Float32(0), .23-fine)*2
            var relief = .28 + .28*fine + .08*neighbor - .48*pore
            var i = y*64+x
            out.heights[i] = relief
            out.pixels[i] = grey(198 + 66*relief)
    return out^

def turned_metal() -> TexCanvas:
    var out = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var grain_row = grain(3,y)
            var tool = .5 + .5*cos(TURN*(Float32(y)/8 + .13*sin(TURN*Float32(x)/64)))
            var profile = .23 + .26*grain_row + .18*tool + .07*grain(x,y)
            var i = y*64+x
            out.heights[i] = profile
            out.pixels[i] = grey(198 + 69*profile)
    return out^

def wrapped_hose() -> TexCanvas:
    var out = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var warp = cos(TURN*Float32(x+2*y)/16)
            var weft = cos(TURN*Float32(x-2*y)/16)
            var ridge = max(warp,weft)
            var relief = .48 + .16*ridge + .12*grain(x,y)
            var i = y*64+x
            out.heights[i] = relief
            out.pixels[i] = grey(191 + 80*relief)
    return out^

def conduit() -> TexCanvas:
    # V follows the wire path in metres. Raised circumferential ribs interrupt at the split seam.
    var out = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var rib = .5 - .5*cos(TURN*Float32(y)/16)
            var seam = Float32(.34) if x==15 or x==16 else Float32(1)
            var relief = (.22 + .60*rib)*seam + .04*grain(x,y)
            var i = y*64+x
            out.heights[i] = relief
            out.pixels[i] = grey(116 + 150*relief)
    return out^

def pleated_paper() -> TexCanvas:
    var out = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var fold = abs(Float32(x%16)-8)/8
            var relief = .18 + .7*fold + .045*grain(x,y)
            var i = y*64+x
            out.heights[i] = relief
            out.pixels[i] = grey(133+128*relief)
    return out^

def battery_material(mut stage: Stage3D) -> StageMaterial:
    # The upper 80 rows cover the battery lid; the last 16 are plain case material.
    var tex = TexCanvas(128,96)
    for y in range(96):
        for x in range(128):
            tex.pixels[y*128+x] = grey(53 + 9*grain(x,y))
            tex.heights[y*128+x] = .44 + .13*grain(x,y)
    var relief = tex.height_to_normal(.7)
    var paper = UInt32(0xFFDADBD2)
    var ink = UInt32(0xFF30383A)
    tex.fill_rect(30,11,69,37,paper)
    tex.fill_rect(30,11,69,7,0xFF596D74)
    # Printed 12 V identifier and polarity symbols under their respective terminals.
    tex.stroke_line(38,25,42,22,ink,width=2)
    tex.stroke_line(42,22,42,36,ink,width=2)
    tex.stroke_line(47,23,55,23,ink,width=2)
    tex.stroke_line(55,23,55,28,ink,width=2)
    tex.stroke_line(55,28,47,35,ink,width=2)
    tex.stroke_line(47,36,55,36,ink,width=2)
    tex.stroke_line(62,22,67,36,ink,width=2)
    tex.stroke_line(67,36,72,22,ink,width=2)
    # Add the fine print rule and narrow bars to the printed label.
    tex.fill_rect(36,41,34,2,0xFF929B9A)
    for x in [78,80,83,87,89,93]:
        tex.fill_rect(x,22,1+(x%2),16,ink)
    tex.fill_rect(14,56,11,2,paper)
    tex.fill_rect(101,56,11,2,0xFFDC6C55)
    tex.fill_rect(106,51,2,12,0xFFDC6C55)
    return mat_pbr(Vec3(1,1,1),.54,.012,albedo_tex=tex.upload_albedo(stage),normal_tex=relief.upload_normal(stage))

def probe_material(mut stage: Stage3D) -> StageMaterial:
    # Connector plastic, machined steel and brass share one draw and selection handle.
    var surface = TexCanvas(96,32)
    var orm = TexCanvas(96,32)
    for y in range(32):
        for x in range(96):
            var i = y*96+x
            var variation = UInt32(Int(12*grain(x,y))) * UInt32(0x010101)
            if x < 32:
                surface.pixels[i] = UInt32(0xFF282F2E) + variation
                orm.pixels[i] = UInt32(0xFFFFB000)
            elif x < 64:
                surface.pixels[i] = UInt32(0xFFC9CACC) + variation
                orm.pixels[i] = UInt32(0xFFFF59E6)
            else:
                surface.pixels[i] = UInt32(0xFFCDA554) + variation
                orm.pixels[i] = UInt32(0xFFFF79DF)
    return mat_pbr(Vec3(1,1,1),1,1,albedo_tex=surface.upload_albedo(stage),orm_tex=orm.upload_orm(stage))

struct Finishes(Movable):
    var alloy: StageMaterial
    var iron: StageMaterial
    var bright: StageMaterial
    var polymer: StageMaterial
    var rubber: StageMaterial
    var bronze: StageMaterial
    var ivory: StageMaterial
    var red: StageMaterial
    var loom: StageMaterial
    var filter: StageMaterial
    var probe: StageMaterial
    var battery: StageMaterial

    def __init__(out self, mut stage: Stage3D):
        var cast = FinishMap(stage,cast_grain(),.93)
        var machined = FinishMap(stage,turned_metal(),.68)
        var wrap = FinishMap(stage,wrapped_hose(),.80)
        var corrugated = FinishMap(stage,conduit(),1.30)
        var paper = FinishMap(stage,pleated_paper(),1.70)
        self.alloy = cast.material(Vec3(.53,.55,.55),.47,.75,2,2)
        self.iron = cast.material(Vec3(.17,.16,.15),.63,.48,2,2)
        self.bright = machined.material(Vec3(.79,.82,.82),.25,.88,1,3)
        self.polymer = cast.material(Vec3(.059,.067,.067),.56,.005,3,3)
        self.rubber = wrap.material(Vec3(.052,.053,.050),.78,0,3,18)
        self.bronze = cast.material(Vec3(.36,.22,.141),.65,.58,2,2)
        self.ivory = cast.material(Vec3(.73,.71,.58),.52,0,3,3)
        self.red = cast.material(Vec3(.58,.054,.026),.48,0,3,3)
        self.loom = corrugated.material(Vec3(.080,.085,.082),.43,.01,1,42)
        self.filter = paper.material(Vec3(.89,.66,.30),.88,0,15,1)
        self.probe = probe_material(stage)
        self.battery = battery_material(stage)
