"""Scroll the water continuously across the three lips on both spillway weirs."""
from std.math import floor
from flint.sketch.browser_geometry import set_uvs

def flow_cascades(handle: Int,time: Float32):
    if handle<0: return
    # Both ends of the texture share the same periodic harmonics.
    var t=time*.43
    var offset=t-floor(t)
    var uv=Array[Float32,192](fill=0)
    for quad in range(24):
        var j=quad%4
        var v0=Float32(0 if j==0 else (.36 if j==1 else (.50 if j==2 else .65)))-offset
        var v1=Float32(.36 if j==0 else (.50 if j==1 else (.65 if j==2 else 1.15)))-offset
        var i=quad*8
        uv[i+1]=v0
        uv[i+2]=2
        uv[i+3]=v0
        uv[i+4]=2
        uv[i+5]=v1
        uv[i+7]=v1
    _=set_uvs(handle,0,Span(uv))
