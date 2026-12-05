"""Magnetic lane suspension, induction gates and two timed laps."""
from std.math import sqrt, floor, max, min
from flint.core.detmath import det_atan2 as atan2, det_sin as sin
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get_int, state_set_int, state_get as get, state_set as put
from course import TAU, tangent, lane_point, bank, gate_lane
from vehicle import bind_vehicle, pose, shadow

# Shared HUD protocol: race phase, elapsed time, completion, speed, charge,
# gates passed, steering, brake and thrust. Aim point and eye are published at 20.
comptime STEP=Float32(1.0/90)

def restart():
    for i in range(20): put(i,0)
    put(4,.72)
    put(0,1)

@export("flint_control")
def control(k: Int32,v: Float32) abi("C"):
    if k==0: restart()
    elif k>=1 and k<=3: put(Int(k)+6,v)
    elif k==4:
        if get(0)==1: put(0,3)
        elif get(0)==3: put(0,1)

@export("flint_read")
def read(k: Int32) abi("C") -> Float32:
    if k>=64 and k<192:
        var p=lane_point(TAU*Float32((Int(k)-64)//2)/64,0)
        return p.x if k%2==0 else p.z
    if k==60: return 1
    return get(Int(k))

def tick():
    if get(0)!=1: return
    var t=get(11)
    var lane=get(12)
    var slide=get(13)
    var speed=get(3)
    var energy=get(4)
    var effect=max(Float32(0),get(10)-STEP)
    var hit=max(Float32(0),get(14)-STEP)
    var boosting=get(9)>.5 and energy>.02 and get(8)<.5
    var goal=Float32(27) if get(8)>.5 else Float32(85) if boosting or effect>.4 else Float32(54)
    speed+=(goal-speed)*STEP*Float32(2.7 if get(8)>.5 else 1.4)
    var turn=sin(2*t+.5)+.58*sin(3*t)
    slide+=(get(7)*25-turn*speed*.10-slide*2.8)*STEP
    lane+=slide*STEP
    if abs(lane)>5.65:
        lane=Float32(5.65) if lane>0 else Float32(-5.65)
        slide*=-.30
        if hit<=0:
            speed*=.72
            hit=.55
    var next=t+speed*STEP/tangent(t).length()
    energy=max(Float32(0),min(Float32(1),energy+STEP*Float32(-.31 if boosting else .056)))
    var gate=Int(floor(t*8/TAU-.54))+1
    if next>=(Float32(gate)+.54)*TAU/8 and abs(lane-gate_lane(gate))<=2.05:
        energy=min(Float32(1),energy+.34)
        put(5,get(5)+1)
        effect=1.15
    var elapsed=get(1)+STEP
    if next>=2*TAU:
        elapsed-=STEP*(next-2*TAU)/(next-t)
        next=2*TAU
        put(0,2)
    put(1,elapsed)
    put(2,next/(2*TAU))
    put(3,speed)
    put(4,energy)
    put(10,effect)
    put(11,next)
    put(12,lane)
    put(13,slide)
    put(14,hit)
    put(15,Float32(Int(boosting)))

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    if get(40)==0:
        bind_vehicle()
        state_set_int(90,find_draw("Twin plasma jets"))
        put(4,.72)
        put(40,1)
    var left=get(16)+min(dt,Float32(.14))
    while left>=STEP:
        tick()
        left-=STEP
    put(16,left)
    var t=get(11)
    var l=get(12)
    var f=tangent(t).normalized()
    var p=lane_point(t,l,.52+.075*sin(time*5))
    var yaw=atan2(f.x,f.z)*57.29578
    var pitch=-atan2(f.y,sqrt(f.x*f.x+f.z*f.z))*57.29578
    var roll=bank(t)*50-get(13)*1.8
    pose(p,pitch,yaw,roll)
    var exhaust=state_get_int(90)
    var exit=p-f*Float32(2.19)
    set_position(exhaust,exit.x,exit.y,exit.z)
    set_rotation(exhaust,pitch,yaw,roll)
    var flame=(.30+get(3)*.008+get(15)*1.12)*(1+.09*sin(time*27))
    set_scale(exhaust,1,1,flame)
    shadow(lane_point(t,l,.12),-atan2(f.y,sqrt(f.x*f.x+f.z*f.z))*57.29578,yaw,bank(t)*53)
    var eye=p-f*(7.65+get(3)*.028)
    var target=lane_point(t+.040,l*.84,1.35)
    put(20,eye.x)
    put(21,eye.y+3.60)
    put(22,eye.z)
    put(23,target.x)
    put(24,target.y)
    put(25,target.z)
