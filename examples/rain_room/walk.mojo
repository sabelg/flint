"""Freestanding Flint walking controller. Shared host buffer in metres and radians."""
from std.math import abs, max, min, sqrt, sin, cos

comptime FPtr = Pointer[Float32, MutAnyOrigin]


def clear_at(st: FPtr, count: Int, x: Float32, z: Float32) -> Bool:
    comptime R = Float32(0.212)
    if (x < st[unsafe_offset=8]+R or x > st[unsafe_offset=9]-R or
            z < st[unsafe_offset=10]+R or z > st[unsafe_offset=11]-R):
        return False
    for j in range(count):
        var i=12+4*j
        var dx=max(Float32(0),abs(x-st[unsafe_offset=i])-st[unsafe_offset=i+2])
        var dz=max(Float32(0),abs(z-st[unsafe_offset=i+1])-st[unsafe_offset=i+3])
        if dx*dx+dz*dz<R*R:
            return False
    return True


@export("flint_walk")
def flint_walk(address: Int, count: Int, dt: Float32, fwd: Float32, strafe: Float32,
               speed: Float32, turn: Float32, tilt: Float32) abi("C") -> Int32:
    var s=FPtr(unsafe_from_address=address)
    var yaw=s[unsafe_offset=3]+turn
    s[unsafe_offset=3]=yaw
    s[unsafe_offset=4]=min(Float32(1.37),max(Float32(-1.37),s[unsafe_offset=4]+tilt))
    var scale=speed/max(Float32(1),sqrt(fwd*fwd+strafe*strafe))
    var t=min(Float32(0.08),max(Float32(0),dt))
    var weight=min(Float32(1),t*15)
    var vx=s[unsafe_offset=5]
    var vz=s[unsafe_offset=6]
    vx+=((fwd*sin(yaw)+strafe*cos(yaw))*scale-vx)*weight
    vz+=((-fwd*cos(yaw)+strafe*sin(yaw))*scale-vz)*weight
    s[unsafe_offset=5]=vx
    s[unsafe_offset=6]=vz
    var x=s[unsafe_offset=0]
    var z=s[unsafe_offset=2]
    var steps=1+Int(t*speed*20)
    for _ in range(steps):
        var nx=x+vx*t/Float32(steps)
        var nz=z+vz*t/Float32(steps)
        if clear_at(s,count,nx,z):
            x=nx
        if clear_at(s,count,x,nz):
            z=nz
    s[unsafe_offset=0]=x
    s[unsafe_offset=2]=z
    return 1 if clear_at(s,count,x,z) else 0
