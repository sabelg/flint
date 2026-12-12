"""Animate one shared atlas tile using the two moving ripple fields."""
from std.math import floor
from flint.sketch.browser_textures import write_texture_region
from art.atlas import tile
from art.water_light import WATER_LIGHT

def sample(x:Int,z:Int) -> Float32:
    return Float32(Int(WATER_LIGHT.as_bytes()[(z%24)*24+x%24])-65)

def ripple(texture:Int,time:Float32):
    if texture<=0: return
    # Crossfade fractional texel offsets to keep the slow current continuous.
    var t=time*2.4
    var whole=Int(floor(t))%24
    var f=t-floor(t)
    var pixels=Array[UInt32,32*32](fill=0)
    for y in range(32):
        for x in range(32):
            var sx=min(23,max(0,x-4))
            var sy=min(23,max(0,y-4))
            var a=sample(sx+whole,sy)*(1-f)+sample(sx+whole+1,sy)*f
            var b=sample(sx,sy+whole)*(1-f)+sample(sx,sy+whole+1)*f
            var light=Int(.68*a+.32*b)-16
            pixels[y*32+x]=0xff000000+UInt32((65+light)*65536+(148+light)*256+164+light)
    var n=tile(192,2)
    _=write_texture_region(texture,n%16*32,n//16*32,32,32,Span(pixels))
