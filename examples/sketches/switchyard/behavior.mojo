"""Walk, drive and transfer three marked pallets. Loose cargo rolls and slows after impact."""
from std.math import abs, max, min, sqrt
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.sketch.browser_lights import set_sun_shadow
from flint.sketch.browser import find_draw, set_position, set_rotation, set_scale, state_get, state_get_int, state_set, state_set_int

comptime DRIVER_X=1
comptime DRIVER_Z=2
comptime LIFT_X=3
comptime LIFT_Z=4
comptime RIDING=5
comptime LOAD=6  # zero for empty; otherwise one plus the pallet index
comptime DONE=7
comptime STICK_X=8
comptime STICK_Z=9
comptime VX=10
comptime VZ=11
comptime ANGLE=12
comptime NOTICE=13  # operational feedback for the HUD
comptime TIME=14
comptime LAST_HEADING=15
comptime LIFT_ANGLE=16
comptime CARGO=30  # five slots per crate: x, z, vx, vz, stowed
comptime HANDLES=64
comptime LIFT_DRAW=80
comptime CARRIAGE_DRAW=116
comptime FORK_HEIGHT=17

def bind_parts(name:StaticString,start:Int):
    var count=0
    while count<32:
        var draw=find_draw(name,count)
        if draw<0: break
        state_set_int(start+count,draw)
        count+=1
    state_set_int(start-1,count)

def pose_parts(start:Int,x:Float32,h:Float32,z:Float32,yaw:Float32):
    for i in range(state_get_int(start-1)):
        var draw=state_get_int(start+i)
        set_position(draw,x,h,z)
        set_rotation(draw,0,yaw,0)


def reset():
    for i in range(1,48):
        state_set(i,0)
    state_set(DRIVER_X,-3.6)
    state_set(DRIVER_Z,5.8)
    state_set(LIFT_X,-6.4)
    state_set(LIFT_Z,4.8)
    for i in range(3):
        state_set(CARGO+i*5,Float32(i-1)*5.4)
        state_set(CARGO+i*5+1,3.45)

def initialize():
    if state_get(0)==1: return
    state_set(0,1)
    _=set_sun_shadow(0,1.6,0,19,.62)
    state_set_int(HANDLES,find_draw("Yard worker"))
    state_set_int(HANDLES+5,find_draw("Seated operator"))
    state_set_int(HANDLES+6,find_draw("Left sleeve"))
    state_set_int(HANDLES+7,find_draw("Right sleeve"))
    state_set_int(HANDLES+8,find_draw("Left boot"))
    state_set_int(HANDLES+9,find_draw("Right boot"))
    bind_parts("Yard forklift",LIFT_DRAW)
    bind_parts("Fork carriage",CARRIAGE_DRAW)
    for i in range(3):
        state_set_int(HANDLES+i+2,find_draw("Cargo",i))
    reset()

def dist2(x: Float32,z: Float32,px: Float32,pz: Float32) -> Float32:
    return (x-px)*(x-px)+(z-pz)*(z-pz)

def dismount():
    if state_get(RIDING)==0: return
    if state_get(LOAD)!=0:
        state_set(NOTICE,4)
        return
    state_set(RIDING,0)
    state_set(DRIVER_X,max(Float32(-10.8),min(Float32(11.5),state_get(LIFT_X)+1.5)))
    state_set(DRIVER_Z,state_get(LIFT_Z))
    state_set(VX,0)
    state_set(VZ,0)
    state_set(NOTICE,0)

def operate():
    var x=state_get(LIFT_X)
    var z=state_get(LIFT_Z)
    if state_get(RIDING)==0:
        if dist2(x,z,state_get(DRIVER_X),state_get(DRIVER_Z))<=6.25:
            state_set(RIDING,1)
            state_set(VX,0)
            state_set(VZ,0)
            state_set(ANGLE,state_get(LIFT_ANGLE))
            state_set(NOTICE,0)
        else: state_set(NOTICE,1)
        return
    var load=Int(state_get(LOAD))
    if load>0:
        var i=load-1
        var target=Float32(i-1)*6.4
        var a=state_get(LIFT_ANGLE)*.017453293
        var fx=x+1.37*det_sin(a)
        var fz=z+1.37*det_cos(a)
        if dist2(fx,fz,target,-3.8)<5 or dist2(x,z,target,-3.8)<4:
            state_set(CARGO+i*5,target)
            state_set(CARGO+i*5+1,-3.8)
            state_set(CARGO+i*5+4,1)
            state_set(DONE,state_get(DONE)+1)
            state_set(NOTICE,0)
        else:
            state_set(CARGO+i*5,fx)
            state_set(CARGO+i*5+1,fz)
            state_set(NOTICE,3)
        state_set(LOAD,0)
        return
    var nearest=Float32(6.25)
    var index= -1
    for i in range(3):
        var slot=CARGO+i*5
        if state_get(slot+4)>0: continue
        var d=dist2(x,z,state_get(slot),state_get(slot+1))
        if d<nearest:
            nearest=d
            index=i
    if index>=0:
        state_set(LOAD,Float32(index+1))
        state_set(CARGO+index*5+2,0)
        state_set(CARGO+index*5+3,0)
        state_set(NOTICE,0)
    else: state_set(NOTICE,2)

@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    initialize()
    if key==0: reset()
    elif key==1: state_set(STICK_X,value)
    elif key==2: state_set(STICK_Z,value)
    elif key==3 and state_get(DONE)<3: operate()
    elif key==4: dismount()

@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    initialize()
    return state_get(Int(key))

@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    initialize()
    var d=min(max(Float32(0),dt),Float32(.06))
    var riding=Int(state_get(RIDING))
    var pos=DRIVER_X if riding==0 else LIFT_X
    var motion=Float32(1) if state_get(DONE)<3 else Float32(0)
    state_set(TIME,state_get(TIME)+d*motion)
    var speed=Float32(3.5 if riding==0 else 5.8)*motion
    if state_get(LOAD)>0: speed*=.77
    var mx=state_get(STICK_X)
    var mz=state_get(STICK_Z)
    var length=max(Float32(1),sqrt(mx*mx+mz*mz))
    var response=min(Float32(1),d*Float32(9 if riding==0 else 5))
    var vx=state_get(VX)+(mx*speed/length-state_get(VX))*response
    var vz=state_get(VZ)+(mz*speed/length-state_get(VZ))*response
    var x=max(Float32(-10.8),min(Float32(11.65),state_get(pos)+vx*d))
    var z=max(Float32(-5.8),min(Float32(8.35),state_get(pos+1)+vz*d))
    state_set(pos,x)
    state_set(pos+1,z)
    state_set(VX,vx)
    state_set(VZ,vz)
    if vx*vx+vz*vz>.06:
        var yaw=det_atan2(vx,vz)*57.29578
        var diff=yaw-state_get(ANGLE)
        if diff>180: diff-=360
        if diff< -180: diff+=360
        var new_yaw=state_get(ANGLE)+diff*min(Float32(1),d*11)
        if new_yaw>180: new_yaw-=360
        if new_yaw< -180: new_yaw+=360
        state_set(ANGLE,new_yaw)
        if riding: state_set(LIFT_ANGLE,new_yaw)
    var driver=state_get_int(HANDLES)
    var yaw=state_get(LIFT_ANGLE)*.017453293
    var carry_height=Float32(.395) if state_get(LOAD)>0 else Float32(0)
    var raise_by=state_get(FORK_HEIGHT)+(carry_height-state_get(FORK_HEIGHT))*min(Float32(1),d*8)
    state_set(FORK_HEIGHT,raise_by)
    pose_parts(LIFT_DRAW,state_get(LIFT_X),.07,state_get(LIFT_Z),state_get(LIFT_ANGLE))
    pose_parts(CARRIAGE_DRAW,state_get(LIFT_X),.07+raise_by,state_get(LIFT_Z),state_get(LIFT_ANGLE))
    var seated=state_get_int(HANDLES+5)
    var direction=state_get(ANGLE)
    if riding:
        set_position(seated,x,.07,z)
        set_rotation(seated,0,direction,0)
        set_position(driver,0,-5,0)
        for i in range(4):
            set_position(state_get_int(HANDLES+6+i),0,-5,0)
    else:
        set_position(seated,0,-5,0)
        var gait=det_sin(time*9)*min(Float32(1),sqrt(vx*vx+vz*vz)/3.2)
        var floor=Float32(.08)+.025*abs(gait)
        var radians=direction*.017453293
        set_position(driver,x,floor,z)
        set_rotation(driver,0,direction,0)
        for i in range(4):
            var side=Float32(-1 if i%2==0 else 1)
            var arm=i<2
            var dx=side*Float32(.198 if arm else .109)
            var dy=Float32(1.234 if arm else .741)
            var limb=state_get_int(HANDLES+6+i)
            set_position(limb,x+dx*det_cos(radians)-.018*det_sin(radians),floor+dy,z-dx*det_sin(radians)-.018*det_cos(radians))
            set_rotation(limb,gait*side*Float32(19 if arm else -24),direction,0)
    for i in range(3):
        var slot=CARGO+i*5
        var cx=state_get(slot)
        var cz=state_get(slot+1)
        var h=Float32(.09)
        if Int(state_get(LOAD))==i+1:
            cx=x+1.37*det_sin(yaw)
            cz=z+1.37*det_cos(yaw)
            h=.165+raise_by
        elif state_get(slot+4)==0:
            var dx=cx-x
            var dz=cz-z
            var sep=sqrt(dx*dx+dz*dz)
            var radius=Float32(1.19 if riding else .84)
            if sep<radius and sep>.001:
                var impulse=max(Float32(0),(dx*vx+dz*vz)/sep)
                cx+=dx/sep*(radius-sep)
                cz+=dz/sep*(radius-sep)
                state_set(slot+2,dx/sep*impulse*.65)
                state_set(slot+3,dz/sep*impulse*.65)
            var friction=max(Float32(0),1-d*4.8)
            state_set(slot+2,state_get(slot+2)*friction)
            state_set(slot+3,state_get(slot+3)*friction)
            cx=max(Float32(-10.5),min(Float32(11.5),cx+d*state_get(slot+2)))
            cz=max(Float32(-5.6),min(Float32(8.25),cz+d*state_get(slot+3)))
        state_set(slot,cx)
        state_set(slot+1,cz)
        set_position(state_get_int(HANDLES+i+2),cx,h,cz)
