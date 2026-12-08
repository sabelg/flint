"""Bake seeded oxidation over the photographed conservatory iron."""
from std.math import max, min
from std.sys import argv
from flint.assets.image import write_png
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import parse_json
from flint.platform.os import read_bytes
from flint.procedural.pbr_catalog import periodic_fbm2d

def argb(r: Float32,g: Float32,b: Float32) -> UInt32:
    return UInt32(0xff000000) | (UInt32(r)<<16) | (UInt32(g)<<8) | UInt32(b)

def main() raises:
    var args=argv()
    if len(args)!=4: raise Error("Expected recipe, iron albedo and output directory")
    var doc=parse_json(read_bytes(args[1]))
    if not doc.valid: raise Error("Invalid patina recipe")
    var amount=Float32(doc.number(doc.object_get(doc.root,"patina_amount"),.5))
    var seed=UInt32(doc.integer(doc.object_get(doc.root,"seed"),184))
    var image=decode_image_auto(read_bytes(args[2]))
    if image.width<=0 or image.height<=0: raise Error("Cannot decode painted iron")
    var masks=List[UInt32](capacity=len(image.pixels))
    var orm=List[UInt32](capacity=len(image.pixels))
    for y in range(image.height):
        for x in range(image.width):
            var i=y*image.width+x
            var u=(Float32(x)+.5)/Float32(image.width)
            var v=(Float32(y)+.5)/Float32(image.height)
            var c=image.pixels[i]
            var r=Float32((c>>16)&255)
            var g=Float32((c>>8)&255)
            var b=Float32(c&255)
            var recess=1-(r*.2126+g*.7152+b*.0722)/255
            var runoff=periodic_fbm2d(u,v,12,3,4,.55,seed)
            var threshold=.89-.63*amount
            var m=amount*max(Float32(0),min(Float32(1),(runoff*.68+recess*.32-threshold)*6))
            var grain=.74+.26*recess
            image.pixels[i]=argb(r+(66*grain-r)*m,g+(131*grain-g)*m,b+(109*grain-b)*m)
            masks.append(argb(255*m,255*m,255*m))
            orm.append(argb(255,255*(.44+.40*m),255*(.49-.43*m)))
    if not write_png(args[3]+"/albedo.png",image.pixels,image.width,image.height,stamped=False): raise Error("Cannot write patina albedo")
    if not write_png(args[3]+"/mask.png",masks,image.width,image.height,stamped=False): raise Error("Cannot write patina mask")
    if not write_png(args[3]+"/orm.png",orm,image.width,image.height,stamped=False): raise Error("Cannot write patina ORM")
