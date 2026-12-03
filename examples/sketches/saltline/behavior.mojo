"""Fixed-step arcade race, exported as Mojo WebAssembly inside the offline page."""
from std.math import floor, max, min, sqrt
from flint.core.detmath import det_atan as atan, det_atan2 as atan2, det_sin as sin
from flint.sketch.browser import find_draw, set_emission, set_position, set_rotation, set_scale, state_get, state_get_int, state_set, state_set_int
from course import TAU, bank, curvature, pad_lane, tangent, track

comptime PHASE=0  # grid, countdown, race, finish, paused
comptime CLOCK=1
comptime SPEED=2
comptime ANGLE=3
comptime LANE=4
comptime SLIDE=5
comptime CHARGE=6
comptime BOOST=7
comptime STEER=8
comptime BRAKE=9
comptime COUNTDOWN=10
comptime LAP_START=11
comptime FASTEST=12
comptime RANK=13
comptime CONTACT=14
comptime PAD=15
comptime ACCUMULATED=16
comptime PAUSED_FROM=17
comptime LAST_PAD=18
comptime INITIALIZED=19
comptime EYE=20
comptime TARGET=23
comptime RIVALS=30
comptime MARSHAL=40
comptime WAKE=44
comptime SHADOW=48
# Imported material primitives share one hull origin. Cache their capture handles
# once so banking, steering and hover are applied to the complete airframe.
comptime PART_START=52  # Five offsets delimit the four contiguous hull groups.
comptime ROTORS=57
comptime PART_HANDLES=65
comptime STEP=Float32(1.0/120.0)


def reset_race():
    for i in range(19):
        state_set(i,0)
    state_set(CHARGE,.6)
    state_set(LAST_PAD,-1)
    state_set(RANK,4)
    for i in range(3):
        state_set(RIVALS+i,.065+.049*Float32(i))


def initialize():
    if state_get(INITIALIZED)>0: return
    var count=0
    for i in range(4):
        state_set_int(PART_START+i,count)
        var part=0
        while PART_HANDLES+count<256:
            var handle=find_draw("Player",part)
            if i==1: handle=find_draw("Kite",part)
            if i==2: handle=find_draw("Beacon",part)
            if i==3: handle=find_draw("Violet",part)
            if handle<0: break
            set_scale(handle,-1,1,1)
            state_set_int(PART_HANDLES+count,handle)
            part+=1
            count+=1
    state_set_int(PART_START+4,count)
    for i in range(3):
        state_set_int(MARSHAL+i,find_draw("Marshal light",i))
    for i in range(8):
        state_set_int(ROTORS+i,find_draw("Turbine rotor",i))
    for i in range(4):
        state_set_int(WAKE+i,find_draw("Ion wake",i))
        state_set_int(SHADOW+i,find_draw("Hover shadow",i))
    reset_race()
    state_set(INITIALIZED,1)


def rival_lane(i: Int, t: Float32) -> Float32:
    return Float32(i-1)*3.85+1.45*sin(t*2+Float32(i))


def pose_ships():
    var t=state_get(ANGLE)
    var lane=state_get(LANE)
    for i in range(4):
        var a=t if i==0 else state_get(RIVALS+i-1)
        var x=lane if i==0 else rival_lane(i-1,a)
        var f=tangent(a)
        var p=track(a,x,.86+.095*sin(state_get(CLOCK)*5+Float32(i)*2))
        var roll=atan(bank(a))*57.2958
        if i==0: roll-=state_get(SLIDE)*.88
        var pitch=-atan2(f.y,sqrt(f.x*f.x+f.z*f.z))*57.2958
        var yaw=atan2(f.x,f.z)*57.2958
        for part in range(state_get_int(PART_START+i),state_get_int(PART_START+i+1)):
            var handle=state_get_int(PART_HANDLES+part)
            set_position(handle,p.x,p.y,p.z)
            set_rotation(handle,pitch,yaw,roll)
        var jet=state_get_int(WAKE+i)
        var outlet=p-f.normalized()*2.32
        set_position(jet,outlet.x,outlet.y,outlet.z)
        var plume=.73+.12*sin(state_get(CLOCK)*8+Float32(i))
        if i==0:
            plume=.22+state_get(SPEED)*.006+(Float32(.70) if state_get(BOOST)>0 else Float32(0))
        set_scale(jet,1,1,plume)
        set_rotation(jet,pitch,yaw,roll)
        var shadow=state_get_int(SHADOW+i)
        set_position(shadow,p.x,track(a,x,.095).y,p.z)
        set_rotation(shadow,pitch,yaw,atan(bank(a))*57.2958)



def prepare_chase_view():
    var t=state_get(ANGLE)
    var lane=state_get(LANE)
    var forward=tangent(t).normalized()
    var point=track(t,lane,.9)
    var eye=point-forward*(9.6+state_get(SPEED)*.022)
    var aim=track(t+.034,lane*.85,1.36)
    state_set(EYE,eye.x)
    state_set(EYE+1,eye.y+4.55)
    state_set(EYE+2,eye.z)
    state_set(TARGET,aim.x)
    state_set(TARGET+1,aim.y)
    state_set(TARGET+2,aim.z)


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    initialize()
    if key==0:
        reset_race()
        state_set(COUNTDOWN,3)
        state_set(PHASE,1)
    elif key==1: state_set(STEER,max(Float32(-1),min(Float32(1),value)))
    elif key==2: state_set(BRAKE,value)
    elif key==3 and state_get(PHASE)==2 and state_get(CHARGE)>=.55 and state_get(BOOST)<=0:
        state_set(CHARGE,state_get(CHARGE)-.55)
        state_set(BOOST,1.65)
    elif key==4:
        var p=state_get(PHASE)
        if p==1 or p==2:
            state_set(PAUSED_FROM,p)
            state_set(PHASE,4)
            state_set(STEER,0)
            state_set(BRAKE,0)
            state_set(ACCUMULATED,0)
        elif p==4: state_set(PHASE,state_get(PAUSED_FROM))


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    if key>=64 and key<256:
        var sample=Int(key)-64
        var point=track(TAU*Float32(sample//2)/96,0)
        return point.x if sample%2==0 else point.z
    return state_get(Int(key))


def tick():
    var phase=state_get(PHASE)
    if phase==1:
        var left=state_get(COUNTDOWN)-STEP
        state_set(COUNTDOWN,left)
        if left<=0: state_set(PHASE,2)
        return
    if phase!=2: return
    var t=state_get(ANGLE)
    var lane=state_get(LANE)
    var speed=state_get(SPEED)
    var boost=max(Float32(0),state_get(BOOST)-STEP)
    var brake=state_get(BRAKE)>.5
    var goal=Float32(40) if brake else (Float32(104) if boost>0 else Float32(76))
    speed+=(goal-speed)*min(Float32(1),STEP*Float32(1.8 if brake or boost>0 else .79))
    var slide=state_get(SLIDE)
    var drift=-curvature(t)*speed*speed*.23
    slide+=(state_get(STEER)*Float32(66 if brake else 47)+drift-slide*3.2)*STEP
    lane+=slide*STEP
    var contact=max(Float32(0),state_get(CONTACT)-STEP)
    if abs(lane)>7.1:
        lane=Float32(7.1) if lane>0 else Float32(-7.1)
        slide*=-.28
        speed=max(Float32(22),speed-45*STEP)
        if contact==0:
            speed*=.78
            contact=.65
    var next=t+speed*STEP/tangent(t).length()
    var clock=state_get(CLOCK)+STEP
    var sector=Int(floor(next*4/TAU))
    var u=next*4/TAU-Float32(sector)
    var charge=min(Float32(1),state_get(CHARGE)+STEP*.022)
    var pad=max(Float32(0),state_get(PAD)-STEP)
    if u>=.4 and u<=.432 and abs(lane-pad_lane(sector))<2 and sector!=Int(state_get(LAST_PAD)):
        state_set(LAST_PAD,Float32(sector))
        charge=min(Float32(1),charge+.4)
        boost=max(boost,.8)
        pad=.9
    var rank=1
    for i in range(3):
        var a=state_get(RIVALS+i)
        var pace=(64+Float32(i)*3.8+4*sin(2*a+Float32(i)))*min(Float32(1),clock*.65)
        var rival=a+pace*STEP/tangent(a).length()
        state_set(RIVALS+i,rival)
        if rival>next: rank+=1
        var gap=next-rival
        gap-=TAU*floor(gap/TAU+.5)
        if contact==0 and abs(gap)*tangent(t).length()<3.2 and abs(lane-rival_lane(i,rival))<2:
            speed*=.85
            slide=Float32(10) if lane>=rival_lane(i,rival) else Float32(-10)
            contact=.9
    if Int(floor(next/TAU))>Int(floor(t/TAU)):
        var crossing=clock-STEP+(TAU*floor(next/TAU)-t)/(next-t)*STEP
        var lap=crossing-state_get(LAP_START)
        if state_get(FASTEST)==0 or lap<state_get(FASTEST): state_set(FASTEST,lap)
        state_set(LAP_START,crossing)
        if next>=3*TAU:
            clock=crossing
            next=3*TAU
            state_set(PHASE,3)
    state_set(CLOCK,clock)
    state_set(SPEED,speed)
    state_set(ANGLE,next)
    state_set(LANE,lane)
    state_set(SLIDE,slide)
    state_set(CHARGE,charge)
    state_set(BOOST,boost)
    state_set(RANK,Float32(rank))
    state_set(CONTACT,contact)
    state_set(PAD,pad)


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    initialize()
    # The viewer installs the camera before calling this frame callback. Draw the
    # matching ship poses, then prepare both the next race state and its camera.
    pose_ships()
    var phase=state_get(PHASE)
    if phase==4: phase=state_get(PAUSED_FROM)
    for i in range(3):
        var lit=phase==1 and state_get(COUNTDOWN)<=Float32(3-i)
        var green=phase==2 and state_get(CLOCK)<2
        set_emission(state_get_int(MARSHAL+i),Float32(Int(lit))*2.3,Float32(Int(green))*2.4,Float32(Int(green))*.10)
    for rotor in range(8):
        set_rotation(state_get_int(ROTORS+rotor),0,0,state_get(CLOCK)*(11+Float32(rotor%3)))
    var left=state_get(ACCUMULATED)+min(Float32(.20),max(Float32(0),dt))
    while left>=STEP:
        tick()
        left-=STEP
    state_set(ACCUMULATED,left)
    prepare_chase_view()
