"""Small, baked PBR tiles shared by the exterior and cabin of the double cab."""
from std.math import cos
from flint.core.math import Vec3
from flint.procedural.textures import TexCanvas, mat_pbr, TEX_KIND_ALBEDO, TEX_KIND_NORMAL
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D


def grey(value: Float32) -> UInt32:
    var v = UInt32(Int(max(Float32(0),min(Float32(255),value))))
    return 0xFF000000 | (v << 16) | (v << 8) | v


def speck(x: Int, y: Int) -> Float32:
    var h = UInt32(x) * UInt32(0x85EBCA6B) + UInt32(y) * UInt32(0xC2B2AE35)
    h ^= h >> 16
    h *= UInt32(0x27D4EB2D)
    return Float32((h ^ (h >> 15)) & 255)/255


struct Tile(Copyable, Movable):
    var color: Int
    var normal: Int

    def __init__(out self, mut stage: Stage3D, canvas: TexCanvas, strength: Float32):
        self.color = stage.upload_procedural_texture(canvas.pixels,canvas.width,canvas.height,TEX_KIND_ALBEDO)
        var normals = canvas.height_to_normal(strength)
        self.normal = stage.upload_procedural_texture(normals.pixels,normals.width,normals.height,TEX_KIND_NORMAL,srgb=False)

    def finish(self, tint: Vec3, rough: Float32, metal: Float32 = 0,
               repeats: Float32 = 1, coating: Float32 = 0, opacity: Float32 = 1) -> StageMaterial:
        var mat = mat_pbr(tint,roughness=rough,metallic=metal,albedo_tex=self.color,
                          normal_tex=self.normal,clearcoat=coating,opacity=opacity)
        mat.asset.uv_scale_x = repeats
        mat.asset.uv_scale_y = repeats
        return mat^


def grille_chrome() -> StageMaterial:
    return mat_pbr(Vec3(.71, .76, .78), roughness=.23, metallic=.84)


def enamel(mut s: Stage3D) -> StageMaterial:
    var c = TexCanvas(64,64)
    for y in range(c.height):
        for x in range(c.width):
            var f=speck(x,y)
            var i=y*c.width+x
            # Flakes change brightness beneath a comparatively smooth topcoat.
            c.pixels[i]=grey(236+10*f+(Float32(8) if f>.93 else Float32(0)))
            c.heights[i]=.48+.045*f
    var tile=Tile(s,c,.28)
    return tile.finish(Vec3(.40,.57,.67),.205,.73,7,.87)


def cloth(mut s: Stage3D) -> Tile:
    var c=TexCanvas(96,96)
    for y in range(c.height):
        for x in range(c.width):
            var warp=Float32(.5)+.5*cos(Float32(x)*1.04719755)
            var weft=Float32(.5)+.5*cos(Float32(y)*1.04719755)
            # Reverse the twill after eight yarns for the seat insert chevron.
            var strand=x//6
            var offset=strand%8 if strand//8==0 else 7-strand%8
            var top=(offset+y//6)%4<2
            var h=warp*(.70+.30*weft) if top else weft*(.70+.30*warp)
            var i=y*c.width+x
            c.heights[i]=.22+.62*h
            c.pixels[i]=grey(157+56*h+(Float32(22) if top else Float32(0))+12*speck(x,y))
    return Tile(s,c,.56)


def moulded_grain(mut s: Stage3D) -> Tile:
    var c=TexCanvas(64,64)
    for y in range(c.height):
        for x in range(c.width):
            # Distance to the nearest two grain centres makes shallow cut lines
            # between irregular pebbles. Wrap the lattice at the tile edges.
            var first: Float32=100
            var second: Float32=100
            for dy in range(-1,2):
                for dx in range(-1,2):
                    var cx=x//8+dx
                    var cy=y//8+dy
                    var px=Float32(cx*8)+1+6*speck((cx+8)%8,(cy+8)%8)
                    var py=Float32(cy*8)+1+6*speck((cy+8)%8+24,(cx+8)%8+4)
                    var d=(px-Float32(x))**2+(py-Float32(y))**2
                    if d<first:
                        second=first
                        first=d
                    elif d<second:
                        second=d
            var h=min(Float32(1),(second-first)*.092)
            var i=y*c.width+x
            c.heights[i]=.3+.38*h+.12*speck(x,y)
            c.pixels[i]=grey(200+31*h+11*speck(x,y))
    return Tile(s,c,.68)


def optics(mut s: Stage3D) -> Tile:
    var c=TexCanvas(96,64)
    for y in range(c.height):
        for x in range(c.width):
            # Moulded prismatic flutes divide each reflector into small cells.
            var ux=Float32((x+(y//8%2)*4)%8)/8
            var uy=Float32(y%8)/8
            var h=min(1-abs(2*ux-1),1-abs(2*uy-1))
            var i=y*c.width+x
            c.heights[i]=h
            c.pixels[i]=grey(192+45*h+18*ux)
    return Tile(s,c,.95)


def glazing(mut s: Stage3D, heated: Bool) -> StageMaterial:
    var c=TexCanvas(256,128)
    for y in range(c.height):
        for x in range(c.width):
            var edge=min(min(x,255-x),min(y,127-y)*2)
            var dot_x=(x+(y//3%2)*2)%4-2
            var dot_y=y%3-1
            var faded=edge<9 and dot_x*dot_x+dot_y*dot_y<=1
            var p=UInt32(0x48F2FAF8)
            if edge<4 or faded:
                p=0xF1343B3C
            elif heated and x>8 and x<247 and y>=22 and y<=112 and (y-22)%10==0:
                p=0xAFAD7858
            c.pixels[y*c.width+x]=p
    var slot=s.upload_procedural_texture(c.pixels,c.width,c.height,TEX_KIND_ALBEDO)
    return mat_pbr(Vec3(.58,.75,.78),roughness=.095,metallic=.13,opacity=.98,albedo_tex=slot)


def display_plate(mut s: Stage3D) -> Int:
    # Dealer-style HILUX display plate, readable on both mounted faces.
    var c=TexCanvas(192,48,0xFFF8F7EE)
    var ink=UInt32(0xFF192126)
    var glyphs: List[Int]=[0b101101111101101,0b111010010010111,0b100100100100111,
                           0b101101101101111,0b101101010101101]
    for letter in range(5):
        for y in range(5):
            for x in range(3):
                if ((glyphs[letter] >> (14-y*3-x)) & 1) != 0:
                    c.fill_rect(32+letter*27+x*7,7+y*7,7,7,ink)
    c.fill_circle(7,24,2,0xFF7A8180)
    c.fill_circle(185,24,2,0xFF7A8180)
    return s.upload_procedural_texture(c.pixels,c.width,c.height,TEX_KIND_ALBEDO)
