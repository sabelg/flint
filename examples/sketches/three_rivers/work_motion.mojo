"""World-space hand targets for the village work rigs."""
from std.math import max, min, sqrt
from flint.core.math import Vec3
from flint.core.detmath import det_atan2, det_cos, det_sin
from flint.sketch.browser import find_draw, crossfade_clip, seek_clip, set_clip_rate, set_position, set_rotation, set_scale, state_get, state_set, state_get_int, state_set_int

comptime WORK=38
comptime WORK_LEFT=39
comptime WORK_TARGET=40
comptime BUILD=1
comptime SOW=2
comptime HARVEST=3
comptime FISH=4
comptime REEL=5
comptime TRACKING=6
comptime CARRY=7
comptime QUARRY=8
comptime TIMBER_RUN=9
comptime SPOON=212
comptime MALLET=213
comptime ROD=214
comptime LINE=215
comptime CRATE=216
comptime HOE=217
comptime SEEDS=218
comptime LOGS=219

def bind_workers():
    state_set_int(SPOON,find_draw("Wooden spoon"))
    state_set_int(MALLET,find_draw("Work mallet"))
    state_set_int(ROD,find_draw("Fishing rod"))
    state_set_int(LINE,find_draw("Fishing line"))
    state_set_int(CRATE,find_draw("Supply crate"))
    state_set_int(HOE,find_draw("Garden hoe"))
    state_set_int(SEEDS,find_draw("Scattered seeds"))
    state_set_int(LOGS,find_draw("Carried timber"))

def work_for(task: Int,target: Int=0):
    state_set(WORK,Float32(task))
    state_set(WORK_TARGET,Float32(target))
    state_set(WORK_LEFT,2.4)

def park(slot: Int):
    set_position(state_get_int(slot),0,-130,0)

def place(slot: Int,p: Vec3,yaw: Float32):
    var handle=state_get_int(slot)
    set_position(handle,p.x,p.y,p.z)
    set_rotation(handle,0,yaw,0)

def span(slot: Int,a: Vec3,b: Vec3):
    # Each articulated part starts at its pivot and points down its local +Z.
    var d=b-a
    var flat=sqrt(d.x*d.x+d.z*d.z)
    var handle=state_get_int(slot)
    set_position(handle,a.x,a.y,a.z)
    set_rotation(handle,-det_atan2(d.y,flat)*57.29578,det_atan2(d.x,d.z)*57.29578,0)
    set_scale(handle,1,1,sqrt(flat*flat+d.y*d.y))

def world(origin: Vec3,yaw: Float32,p: Vec3) -> Vec3:
    var angle=yaw*.01745329252
    var c=det_cos(angle)
    var s=det_sin(angle)
    return origin+Vec3(c*p.x+s*p.z,p.y,-s*p.x+c*p.z)

comptime RESIDENT=166
comptime STIR=10
comptime REST=11
comptime WALK=12

def clip_name(task: Int) -> StaticString:
    if task==STIR: return "Stir"
    if task==BUILD: return "Hammer"
    if task==SOW: return "Sow"
    if task==HARVEST: return "Gather"
    if task==FISH: return "Cast"
    if task==REEL: return "Reel"
    if task==TRACKING: return "Track"
    if task==CARRY or task==TIMBER_RUN: return "Carry"
    if task==QUARRY: return "Quarry"
    if task==WALK: return "Walk"
    return "Idle"

def resident_clip(worker: Int,task: Int,t: Float32):
    var draw=state_get_int(RESIDENT+worker)
    if Int(state_get(200+worker))!=task:
        var locomotion=task==WALK or task==REST
        _=crossfade_clip(draw,clip_name(task),Float32(.12) if locomotion else Float32(0),locomotion)
        _=set_clip_rate(draw,0)
        state_set(200+worker,Float32(task))
    _=seek_clip(draw,t)

def cook_pose(left: Float32):
    var angle=(4-left)*5.6
    var c=det_cos(angle)
    var s=det_sin(angle)
    var origin=Vec3(-5.70,.04,2.56)
    var yaw=Float32(180)
    var grip=Vec3(.07+.095*c,.82+.025*s,.28+.065*s)
    place(RESIDENT,origin,yaw)
    resident_clip(0,STIR,4-left)
    span(SPOON,world(origin,yaw,grip),Vec3(-5.7-.16*c,.677,1.71-.14*s))

def task_pose(worker: Int,task: Int,t: Float32,origin: Vec3,yaw: Float32):
    var beat=det_sin(t*6)
    var lift=.5+.5*beat
    var right=Vec3(.18,.59,.24)
    var tip=Vec3(0,0,0)
    var tool=0
    if task==BUILD or task==QUARRY:
        tool=MALLET
        right=Vec3(.18,.69+.28*lift,.25-.15*lift)
        tip=right+Vec3(.02,-.26+.66*lift,.34-.29*lift)
    elif task==SOW:
        var u=(t*1.4)%1
        place(SEEDS,world(origin,yaw,Vec3(.12+.12*beat+u*.13,.57+.34*u-.70*u*u,.28+.49*u)),0)
    elif task==HARVEST:
        tool=HOE
        right=Vec3(.11,.55+.11*lift,.23+.10*beat)
        tip=Vec3(.16,.12+.11*lift,.74+.19*beat)
    elif task==FISH or task==REEL:
        tool=ROD
        var swing=min(Float32(1),t/.7)
        if task==REEL: swing=.45+.22*beat
        right=Vec3(.13,.76+.09*(1-swing),.23+.12*swing)
        tip=right+Vec3(.14,1.45-swing*.99,1.16*swing-.18)
        var float_pos=Vec3(5.22,-.18+.036*beat,6.85)
        span(LINE,world(origin,yaw,tip),float_pos)
        var depth=Float32(-130) if task==REEL else float_pos.y
        set_position(state_get_int(171),float_pos.x,depth,float_pos.z)
    elif task==CARRY or task==TIMBER_RUN:
        place(LOGS if task==TIMBER_RUN else CRATE,world(origin,yaw,Vec3(0,.57,.27)),yaw)
    place(RESIDENT+worker,origin,yaw)
    resident_clip(worker,task,t)
    if tool!=0: span(tool,world(origin,yaw,right),world(origin,yaw,tip))
