"""Two-link legs, anchored stance feet and counter-swinging arms for the surveyor."""
from std.math import max, min, sqrt
from city_route import floor_height
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get, state_get_int, state_set, state_set_int

comptime PHASE=32
comptime MOTION=33
comptime HEADING=34
comptime POSED=35
comptime PORTRAIT=44
comptime FIRST_LIMB=36
comptime TURN=Float32(6.283185307)
comptime DEGREES=Float32(57.2957795)
comptime THIGH=Float32(.386)
comptime SHIN=Float32(.365)
comptime CYCLE=Float32(1.40)
comptime STANCE=Float32(.54)

def bind_gait():
    state_set_int(PORTRAIT,find_draw("Surveyor portrait"))
    for i in range(2):
        state_set_int(FIRST_LIMB+i,find_draw("Surveyor thigh",i))
        state_set_int(FIRST_LIMB+2+i,find_draw("Surveyor shin",i))
        state_set_int(FIRST_LIMB+4+i,find_draw("Surveyor boot",i))
        state_set_int(FIRST_LIMB+6+i,find_draw("Surveyor arm",i))

def limb_pose(slot: Int,x: Float32,z: Float32,side: Float32,up: Float32,forward: Float32,pitch: Float32,yaw: Float32):
    var c=det_cos(yaw)
    var s=det_sin(yaw)
    var handle=state_get_int(FIRST_LIMB+slot)
    set_position(handle,x+side*c+forward*s,up+floor_height(z),z-side*s+forward*c)
    set_rotation(handle,pitch*DEGREES,yaw*DEGREES,0)

def walk_pose(x: Float32,z: Float32,dx: Float32,dz: Float32,dt: Float32):
    var distance=sqrt(dx*dx+dz*dz)
    var weight=state_get(MOTION)
    if distance<=.0001 and weight==0 and state_get_int(POSED): return
    state_set_int(POSED,1)
    var phase=state_get(PHASE)
    var yaw=state_get(HEADING)
    if distance>.0001:
        yaw=det_atan2(dx,dz)
        phase+=distance/CYCLE
        if phase>=1: phase-=Float32(Int(phase))
        weight=min(Float32(1),weight+dt*10)
    else:
        weight=max(Float32(0),weight-dt*7)
    state_set(HEADING,yaw)
    state_set(PHASE,phase)
    state_set(MOTION,weight)
    var bob=.024*(-det_cos(phase*TURN*2)-1)*weight
    var sway=.017*det_sin(phase*TURN)*weight
    var torso=state_get_int(21)
    set_position(torso,x+sway*det_cos(yaw),bob+floor_height(z),z-sway*det_sin(yaw))
    set_rotation(torso,0,yaw*DEGREES,0)
    var head=state_get_int(PORTRAIT)
    set_position(head,x+sway*det_cos(yaw),bob+floor_height(z),z-sway*det_sin(yaw))
    set_rotation(head,0,yaw*DEGREES,0)
    for i in range(2):
        var side=Float32(2*i-1)
        var t=phase+Float32(i)*.5
        if t>=1: t-=1
        # Linear travel during stance cancels body translation along the ground.
        var reach=CYCLE*(STANCE*.5-t)
        var lift=Float32(0)
        var roll=Float32(0)
        if t>=STANCE:
            var u=(t-STANCE)/(1-STANCE)
            var smooth=u*u*(3-2*u)
            reach=CYCLE*STANCE*(smooth-.5)
            lift=.129*det_sin(u*TURN*.5)
            roll=-.13*det_sin(u*TURN)
        reach*=weight
        lift*=weight
        var hip_y=.838+bob
        var ankle_y=.146+lift
        var down=hip_y-ankle_y
        var line=sqrt(down*down+reach*reach)
        var along=(THIGH*THIGH-SHIN*SHIN+line*line)/(2*line)
        var bend=sqrt(max(Float32(0),THIGH*THIGH-along*along))
        var knee_y=hip_y+(-along*down+bend*reach)/line
        var knee_z=(along*reach+bend*down)/line
        var upper=det_atan2(-knee_z,hip_y-knee_y)
        var lower=det_atan2(knee_z-reach,knee_y-ankle_y)
        limb_pose(i,x,z,side*.105+sway,hip_y,0,upper,yaw)
        limb_pose(2+i,x,z,side*.105+sway*.5,knee_y,knee_z,lower,yaw)
        limb_pose(4+i,x,z,side*.105,ankle_y,reach,roll*weight,yaw)
        limb_pose(6+i,x,z,side*.211+sway,1.307+bob,0,.48*reach/.38,yaw)
