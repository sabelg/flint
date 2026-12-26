"""Postal van handling, route progression, and delivery checks in the Flint WASM runtime."""
from std.math import abs, max, min, sqrt
from flint.core.detmath import det_atan2, det_sin
from flint.sketch.browser_lights import set_sun_shadow
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get, state_get_int, state_set, state_set_int

comptime X=1
comptime Z=2
comptime HEADING=3
comptime VX=4
comptime VZ=5
comptime INPUT_X=6
comptime INPUT_Z=7
comptime STOP=8
comptime AGE=9
comptime NOTICE=10
comptime TREAD_DISTANCE=11
comptime TREAD_INDEX=12
comptime TREADS=36
comptime VAN=80
comptime VAN_PARTS=79
comptime MARKER=21

def recipient_x(n: Int) -> Float32:
    if n==0: return -8.98
    if n==1: return 8.95
    return 6.15

def recipient_z(n: Int) -> Float32:
    if n==0: return -1
    if n==1: return -4.9
    return 7.37

def reset():
    for i in range(1,13):
        state_set(i,0)
    for i in range(24):
        set_position(state_get_int(TREADS+i),0,-2,0)
    state_set(Z,6.4)
    state_set(HEADING,180)

def initialize():
    if state_get(0)==1: return
    state_set(0,1)
    _=set_sun_shadow(0,1.6,0,19,.62)
    for i in range(24):
        state_set_int(TREADS+i,find_draw("Tyre print",i))
    var parts=0
    while parts<32:
        var draw=find_draw("Post van",parts)
        if draw<0: break
        state_set_int(VAN+parts,draw)
        parts+=1
    state_set_int(VAN_PARTS,parts)
    state_set_int(MARKER,find_draw("Delivery envelope"))
    reset()

def blocked(x: Float32,z: Float32) -> Bool:
    for i in range(5):
        var hx=Float32(-4 if i%2==0 else 4)
        var hz=Float32(-3.5 if i<2 else 3.4)
        if i==4:
            hx=-10
            hz=-6.1
        if abs(x-hx)<2.04 and abs(z-hz)<1.70: return True
    return False

@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    initialize()
    if key==0: reset()
    if key==1: state_set(INPUT_X,value)
    if key==2: state_set(INPUT_Z,value)
    if key==3:
        var n=Int(state_get(STOP))
        if n>=3: return
        var dx=state_get(X)-recipient_x(n)
        var dz=state_get(Z)-recipient_z(n)
        if dx*dx+dz*dz<7:
            state_set(STOP,Float32(n+1))
            state_set(NOTICE,0)
        else:
            state_set(NOTICE,2)

@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    initialize()
    return state_get(Int(key))

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    initialize()
    var step=min(max(Float32(0),dt),Float32(.06))
    var n=Int(state_get(STOP))
    if n<3:
        state_set(AGE,state_get(AGE)+step)
        var mx=state_get(INPUT_X)
        var mz=state_get(INPUT_Z)
        var length=max(Float32(1),sqrt(mx*mx+mz*mz))
        var vx=state_get(VX)+(mx*6.5/length-state_get(VX))*min(Float32(1),step*5)
        var vz=state_get(VZ)+(mz*6.5/length-state_get(VZ))*min(Float32(1),step*5)
        var x=min(Float32(12.58),max(Float32(-12.58),state_get(X)+vx*step))
        if blocked(x,state_get(Z)):
            x=state_get(X)
            vx=0
        var z=min(Float32(9.20),max(Float32(-9.20),state_get(Z)+vz*step))
        if blocked(x,z):
            z=state_get(Z)
            vz=0
        var dx=x-state_get(X)
        var dz=z-state_get(Z)
        var distance=state_get(TREAD_DISTANCE)+sqrt(dx*dx+dz*dz)
        if distance>=.58:
            var slot=Int(state_get(TREAD_INDEX))
            var handle=state_get_int(TREADS+slot)
            set_position(handle,x,.107,z)
            set_rotation(handle,0,state_get(HEADING),0)
            state_set(TREAD_INDEX,Float32((slot+1)%24))
            distance=0
        state_set(TREAD_DISTANCE,distance)
        state_set(X,x)
        state_set(Z,z)
        state_set(VX,vx)
        state_set(VZ,vz)
        if vx*vx+vz*vz>.06:
            var angle=det_atan2(vx,vz)*57.29578
            var diff=angle-state_get(HEADING)
            if diff>180: diff-=360
            if diff< -180: diff+=360
            state_set(HEADING,state_get(HEADING)+diff*min(Float32(1),step*10))
            if state_get(HEADING)>180: state_set(HEADING,state_get(HEADING)-360)
            if state_get(HEADING)< -180: state_set(HEADING,state_get(HEADING)+360)
        for i in range(state_get_int(VAN_PARTS)):
            var part=state_get_int(VAN+i)
            set_position(part,x,.07,z)
            set_rotation(part,0,state_get(HEADING),0)
        set_position(state_get_int(MARKER),recipient_x(n),2.14+.12*det_sin(time*3),recipient_z(n))
    set_scale(state_get_int(MARKER),Float32(Int(n<3)),Float32(Int(n<3)),Float32(Int(n<3)))
    state_set(NOTICE,max(Float32(0),state_get(NOTICE)-step))
