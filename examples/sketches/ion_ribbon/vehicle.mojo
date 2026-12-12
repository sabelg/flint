"""Cache all material primitives emitted by a Blender vehicle with baked origins."""
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get_int, state_set_int
from flint.core.math import Vec3

def bind_vehicle():
    state_set_int(98,find_draw("Vehicle ground shadow"))
    var count=0
    while count<80:
        var handle=find_draw("Race vehicle",count)
        if handle<0: break
        state_set_int(100+count,handle)
        count+=1
    state_set_int(99,count)

def pose(p: Vec3,pitch: Float32,yaw: Float32,roll: Float32):
    for i in range(state_get_int(99)):
        var draw=state_get_int(100+i)
        set_position(draw,p.x,p.y,p.z)
        set_rotation(draw,pitch,yaw,roll)

def shadow(p: Vec3,pitch: Float32,yaw: Float32,roll: Float32):
    var draw=state_get_int(98)
    set_position(draw,p.x,p.y,p.z)
    set_rotation(draw,pitch,yaw,roll)
