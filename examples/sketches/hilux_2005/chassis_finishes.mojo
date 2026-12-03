"""Shared UV maps for the Hilux road wheels, tread blocks and swept brake faces."""
from std.math import abs, cos, max, min, sin
from flint.core.math import Vec3
from flint.procedural.textures import TexCanvas, height_to_normal, mat_pbr
from flint.render.font import bitmap_glyph
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D


def gray(v: Int) -> UInt32:
    return UInt32(0xFF000000) | (UInt32(max(0,min(255,v))) * UInt32(0x010101))


def grain(x: Int, y: Int) -> Int:
    # A repeating fine grain compresses well in the offline scene.
    var a = x % 32
    var b = y % 32
    return ((a*197 + b*137 + a*b*31) ^ ((a+b)*29)) & 15


def stamp(mut canvas: TexCanvas, text: String, center: Int):
    # Each side has its own outward-facing UV orientation. Index 17 of the
    # casing profile lies on the second bead, before its closing segment.
    var second_bead = Int(Float32(canvas.height)*17/18)
    for i in range(text.byte_length()):
        var glyph = bitmap_glyph(Int(text.as_bytes()[i]))
        for row in range(7):
            for col in range(5):
                if (glyph >> UInt64(row*5+col)) & 1:
                    for dx in range(2):
                        for dy in range(2):
                            var x = center + 12*i + 2*col + dx - 6*text.byte_length()
                            var y = 63 - row*2 - dy
                            for face in range(2):
                                var oriented = -x if face == 0 else x
                                var px = (canvas.width + oriented) % canvas.width
                                var py = y if face == 0 else second_bead-y
                                var idx = py*canvas.width + px
                                canvas.heights[idx] = 0.71
                                canvas.pixels[idx] = gray(233 + grain(px,py)//3)


def mapped_rubber(mut s: Stage3D, surface: TexCanvas, color: Vec3, strength: Float32) -> StageMaterial:
    var normal = height_to_normal(surface,strength)
    var albedo_slot = s.upload_procedural_texture(surface.pixels,surface.width,surface.height,0)
    var normal_slot = s.upload_procedural_texture(normal.pixels,normal.width,normal.height,1,srgb=False)
    return mat_pbr(color,roughness=.83,albedo_tex=albedo_slot,normal_tex=normal_slot)


def sidewall_finish(mut s: Stage3D) -> StageMaterial:
    # U runs once around the tyre, V follows the complete two-sided section.
    var surface = TexCanvas(1024,256)
    var second_bead = Int(Float32(surface.height)*17/18)
    for y in range(surface.height):
        var side_y = min(y,second_bead-y)
        for x in range(surface.width):
            var noise = grain(x,y)
            var shoulder = side_y>=74 and side_y<=89
            var knurl = shoulder and (x + side_y//2)%8 <= 2
            var ring = side_y==27 or side_y==32 or side_y==47 or side_y==67 or side_y==71
            var relief: Float32 = 0.32 + Float32(noise)*.002
            var value = 193 + noise//2
            if knurl:
                relief+=.10
                value+=8
            if ring:
                relief+=.16
                value+=9
            var idx = y*surface.width+x
            surface.heights[idx] = relief
            surface.pixels[idx] = gray(value)
    stamp(surface,"255/70 R15",0)
    stamp(surface,"RADIAL",512)
    return mapped_rubber(s,surface,Vec3(.070,.074,.076),1.6)


def tread_finish(mut s: Stage3D) -> StageMaterial:
    # Two narrow dogleg sipes cross each block; the deep grooves are geometry.
    var surface = TexCanvas(64,64)
    for y in range(64):
        for x in range(64):
            var offset = min(5, max(0,y-24)) - min(5, max(0,y-39))
            var distance = min(abs(x-20-offset),abs(x-44-offset))
            var idx = y*64+x
            var noise = grain(x,y)
            var groove = distance<=1 and y>=4 and y<=59
            surface.pixels[idx] = gray((126 if groove else 195)+noise)
            surface.heights[idx] = (Float32(.19) if groove else Float32(.54))+Float32(noise)*.003
    return mapped_rubber(s,surface,Vec3(.079,.079,.075),1.35)


def turned_metal(mut s: Stage3D, rotor: Bool) -> StageMaterial:
    # Bands follow the radial UVs of the friction faces and the alloy rim lip.
    var bands = TexCanvas(64,256)
    var orm = TexCanvas(64,256)
    for y in range(256):
        var rings = sin(Float32(y)*2.3316507) + .45*cos(Float32(y)*1.988039)
        for x in range(64):
            var salt = grain(x,y)
            var idx = y*64+x
            var tone = Int(232+7*rings) if rotor else Int(236+5*rings)
            bands.pixels[idx] = gray(tone+salt//3)
            var rough = UInt32(Int(206+15*rings)+salt//2)
            orm.pixels[idx] = 0xFFFF00FF | (rough << 8)
    var a = s.upload_procedural_texture(bands.pixels,64,256,0)
    var o = s.upload_procedural_texture(orm.pixels,64,256,2,srgb=False)
    var base = Vec3(.47,.46,.43) if rotor else Vec3(.66,.68,.69)
    return mat_pbr(base,roughness=Float32(.44) if rotor else Float32(.31),metallic=.88,albedo_tex=a,orm_tex=o)


struct WheelFinishes(Movable):
    var casing: StageMaterial
    var tread: StageMaterial
    var rim: StageMaterial
    var disc: StageMaterial

    def __init__(out self, mut s: Stage3D):
        self.casing = sidewall_finish(s)
        self.tread = tread_finish(s)
        self.rim = turned_metal(s,False)
        self.disc = turned_metal(s,True)
