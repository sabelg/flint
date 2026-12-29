"""Gentle harbor motion and shot-specific shadow framing."""
from flint.core.detmath import det_cos, det_sin
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get, state_set, state_get_int, state_set_int
from flint.sketch.browser_lights import set_sun_shadow

def shadow_for(shot:Int):
    if shot==1: _=set_sun_shadow(0,5,67,56,.65)
    elif shot==2: _=set_sun_shadow(0,6,29,32,.73)
    elif shot==3: _=set_sun_shadow(0,9,-35,42,.69)
    elif shot==4: _=set_sun_shadow(42,5,51,48,.68)
    else: _=set_sun_shadow(0,7,0,110,.66)

@export("flint_control")
def control(key:Int32,value:Float32) abi("C"):
    if key==1:
        shadow_for(Int(value))
        return
    if key!=0: return
    shadow_for(0)
    for i in range(12):
        var hull=find_draw("Moored coaster",i)
        var mirror=find_draw("Coaster reflection",i)
        state_set_int(2+i,hull)
        state_set_int(16+i,mirror)
        if value==0:
            set_rotation(hull,0,0,0)
            set_rotation(mirror,0,0,0)
    var water=find_draw("Brine and wind ripples")
    var birds=find_draw("Harbor gulls")
    state_set_int(30,water)
    state_set_int(31,birds)
    if value==0:
        set_position(water,0,0,0)
        set_position(birds,27,19,51)
        set_rotation(birds,0,0,0)
    state_set(0,value)

@export("flint_frame")
def frame(dt:Float32,time:Float32) abi("C"):
    if state_get(0)==0: return
    for i in range(12):
        var phase=Float32(i)*1.71
        var roll=1.85*det_sin(time*.82+phase)
        var pitch=.68*det_sin(time*1.12+phase)
        set_rotation(state_get_int(2+i),roll,0,pitch)
        set_rotation(state_get_int(16+i),-roll,0,-pitch)
    set_position(state_get_int(30),.15*det_sin(time*.21),0,.20*det_sin(time*.32))
    var t=time*.065
    set_position(state_get_int(31),27+31*det_sin(t),19+1.1*det_sin(t*2),35+16*det_cos(t))
    set_rotation(state_get_int(31),0,90+t*57.29578,5*det_cos(t))
