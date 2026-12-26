"""Road and ordered timing controls for a single gravel stage at an alpine sawmill."""
from std.math import floor, max
from flint.core.detmath import det_sin as sin, det_cos as cos
from flint.core.math import Vec3
comptime TAU = Float32(6.28318530718)
comptime GATES = 12
comptime HALF_WIDTH = Float32(6.25)

def ground(x: Float32,z: Float32) -> Float32:
    var bench=.42*x+.91*z
    var uplift=7.4*sin(x*.012+z*.015)+4.8*cos(z*.031-.63)+3.7*sin(x*.026-z*.017)
    var bowl=max(Float32(0),1-((x-62)/19)**2-((z-60)/12)**2)
    return uplift+2.1*cos(bench*.041)+.62*sin(x*.071+z*.049)-12*bowl*bowl


def waypoint(index: Int) -> Vec3:
    # The knots follow the timber shelf, lake descent, switchback and ridge return.
    var k=(index+16)%16
    if k==0: return Vec3(-41,0,82)
    if k==1: return Vec3(-2,0,92)
    if k==2: return Vec3(49,0,91)
    if k==3: return Vec3(95,0,69)
    if k==4: return Vec3(95,0,26)
    if k==5: return Vec3(64,0,5)
    if k==6: return Vec3(80,0,-31)
    if k==7: return Vec3(114,0,-58)
    if k==8: return Vec3(83,0,-95)
    if k==9: return Vec3(23,0,-105)
    if k==10: return Vec3(-13,0,-82)
    if k==11: return Vec3(-29,0,-37)
    if k==12: return Vec3(-67,0,-39)
    if k==13: return Vec3(-108,0,-57)
    if k==14: return Vec3(-121,0,-17)
    return Vec3(-88,0,34)

def curve(t: Float32) -> Vec3:
    var along=t*(16/TAU)
    var k=Int(floor(along))
    var u=along-Float32(k)
    var a=waypoint(k-1)
    var b=waypoint(k)
    var c=waypoint(k+1)
    var d=waypoint(k+2)
    var first=(c-a)*.5
    var second=a-b*2.5+c*2-d*.5
    var third=(d-a)*.5+(b-c)*1.5
    return b+(first+(second+third*u)*u)*u

def center(t: Float32) -> Vec3:
    var p=curve(t)
    return Vec3(p.x,ground(p.x,p.z),p.z)

def tangent(t: Float32) -> Vec3:
    return curve(t+.001)-curve(t-.001)

def lane_point(t: Float32,lane: Float32,lift: Float32=0) -> Vec3:
    var p=center(t)
    var f=tangent(t).normalized()
    var x=p.x+lane*f.z
    var z=p.z-lane*f.x
    return Vec3(x,ground(x,z)+lift,z)


def pine_site(j: Int) -> Vec3:
    var a=TAU*Float32((j*73)%239)/239
    var lane=Float32(2*(j%2)-1)*(12+Float32((j*17)%33))
    var p=lane_point(a,lane,-.18)
    # Inside hairpins the same verge can overlap another part of the road.
    var clear=True
    for k in range(80):
        var c=center(TAU*Float32(k)/80)
        if (c.x-p.x)*(c.x-p.x)+(c.z-p.z)*(c.z-p.z)<100: clear=False
    if not clear: p.y=-100
    return p
