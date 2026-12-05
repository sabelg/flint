"""A ramp ball drives a second pressure plate at the end of the mill path."""
from flint.core.math import Vec3
from flint.core.detmath import det_sin, det_cos
from flint.sketch.prop_physics import PropBody, BALL
from flint.sketch.mechanisms import PressurePlate, step_gate
from motion import Walker

comptime MILL_X = Float32(-6.4)
comptime RAMP_Z = Float32(14.5)

def mill_plate() -> PressurePlate:
    return PressurePlate(Vec3(MILL_X,.14,RAMP_Z+3.65),.64,.58)

def mill_ball() -> PropBody:
    var ball=PropBody(Vec3(MILL_X,1.34,RAMP_Z),Vec3(.29,.29,.29),1.8,.03)
    ball.preset=BALL
    return ball^

def near_release(walk: Walker) -> Bool:
    return (abs(walk.x-MILL_X)<1.7 and abs(walk.z-RAMP_Z)<1.45 and walk.y<1)

def step_mill(mut state: Float32, mut ball: PropBody, mut walk: Walker,
             previous: Vec3, use: Bool, dt: Float32):
    # 0 = latched, .5 = rolling, 1..2 = gate motion, 2 = fully open.
    if use and state==0 and near_release(walk): state=.5
    if state==.5:
        var h = min(Float32(.06),max(Float32(0),dt))*.25
        for _ in range(4):
            ball.advance(h,Vec3(0,-18,0))
            if ball.center.z<RAMP_Z+2.95:
                _=ball.plane(Vec3(MILL_X,1.05,RAMP_Z),Vec3(0,1,.31).normalized(),1)
            else:
                _=ball.plane(Vec3(0,.14,0),Vec3(0,1,0),2)
            if mill_plate().pressed(ball):
                ball.velocity=Vec3()
                state=1.001
                break
    elif state>=1 and state<2:
        state=1+step_gate(state-1,1.3,dt)
    # Narrow race-side doorway. Its moving timber gate blocks Maroon below head height.
    if state<1.87 and abs(walk.x-MILL_X)<1.18 and abs(walk.z-19.15)<.38:
        walk.z=18.77 if previous.z<=19.15 else 19.53

def cable_vertex(i: Int, angle: Float32) -> Vec3:
    var a=angle*.017453293
    var tip=Vec3(-.73,.18-3.68*det_sin(a),8+3.68*det_cos(a))
    var start=Vec3(-.73,4.65,8)
    var axis=(tip-start).normalized()
    var off=Vec3(.026,0,0) if i%2==0 else Vec3(-.026,0,0)
    if i%4>=2: off=Vec3(0,-axis.z*.029,axis.y*.029)
    if i%4==3: off=off*(-1)
    return (start if i<4 else tip)+off

def in_stream(p: Vec3) -> Bool:
    return p.z>8.12 and p.z<11.88 and abs(p.x)<27

def hit_water(prev: Vec3, next: Vec3, support: Float32) -> Bool:
    return in_stream(next) and next.y-support<=.022 and (not in_stream(prev) or prev.y-support>.022)
