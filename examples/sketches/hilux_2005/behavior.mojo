"""Run the rolling-road model and its DOHC slider-crank assembly in Mojo WebAssembly."""
from std.math import abs, cos, max, min, sin
from flint.core.detmath import det_atan2
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get, state_get_int, state_set, state_set_int
from flint.sketch.browser_lights import set_sun_shadow, set_spot_pose, set_spot_radiance, set_spot_shadow
from dynamics import RAD, TRACK, RoadState, turning_curvature, wheel_steer, wrist


def init():
    if state_get(30) == 0:
        state_set(30,1)
        state_set(3,1)   # First gear, ignition off.
        state_set(8,1)   # Playback rate.
        _ = set_sun_shadow(0,0.75,-0.15,4.8,0.44)
        state_set_int(40,find_draw("Piston 1"))
        state_set_int(41,find_draw("Piston 2"))
        state_set_int(42,find_draw("Piston 3"))
        state_set_int(43,find_draw("Piston 4"))
        state_set_int(44,find_draw("Connecting rod 1"))
        state_set_int(45,find_draw("Connecting rod 2"))
        state_set_int(46,find_draw("Connecting rod 3"))
        state_set_int(47,find_draw("Connecting rod 4"))
        state_set_int(48,find_draw("Crankshaft"))
        state_set_int(49,find_draw("Intake camshaft"))
        state_set_int(50,find_draw("Exhaust camshaft"))
        state_set_int(51,find_draw("Intake camshaft timing pulley"))
        state_set_int(52,find_draw("Supply pump drive shaft pulley"))


def active_circuit_fault() -> Int:
    # 1/2: ECT low/high input. 3/4: fuel pressure signal low/high.
    # A known-good sensor bypasses only an internal sensor fault.
    var cause = Int(state_get(10))
    if cause == 0 or (cause == 1 and state_get(11) > 0.5):
        return 0
    return Int(state_get(9))


@export("flint_control")
def control(key: Int32,value: Float32) abi("C"):
    init()
    var k = Int(key)
    if k == 0 or k == 1 or k == 2 or k == 7:
        state_set(k,min(Float32(1),max(Float32(0),value)))
    elif k == 3:
        state_set(3,Float32(max(-1,min(5,Int(value)))))
    elif k == 4:
        state_set(4,min(Float32(30),max(Float32(-30),value)))
    elif k == 5:
        state_set(5,Float32(max(0,min(2,Int(value)))))
    elif k == 6:
        state_set(6,min(Float32(1085),max(Float32(0),value)))
    elif k == 8:
        state_set(8,min(Float32(1),max(Float32(0.01),value)))
    elif k == 9:
        state_set(9,Float32(max(0,min(4,Int(value)))))
    elif k == 10:
        state_set(10,Float32(max(0,min(2,Int(value)))))
    elif k == 12:
        # Two point lights precede the workshop spot in the captured light table.
        var position = Int(value)
        _ = set_spot_radiance(2, 1, .94, .83, Float32(12) if position > 0 else Float32(0))
        if position > 0:
            var x = Float32(position - 2) * .82
            _ = set_spot_pose(2, x, 1.98, 1.90, 0, .99, 1.46)
        _ = set_spot_shadow(2, Float32(1) if position > 0 and state_get(13) == 0 else Float32(0))
        state_set(12, value)
    elif k == 13:
        state_set(13, value)
        _ = set_spot_shadow(2, Float32(1) if state_get(12) > 0 and value == 0 else Float32(0))
    elif k == 11:
        state_set(11,Float32(1) if value > 0.5 else Float32(0))


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    # 0 speed (km/h), 1 rpm, 2 distance, 3 wheel phase, 4/5 front steering,
    # 6 yaw rate (degrees/s), 7 crank phase.
    var k = Int(key)
    if k == 0:
        return state_get(16)*3.6
    if k == 4 or k == 5:
        return wheel_steer(state_get(4),TRACK*0.5 if k==4 else -TRACK*0.5)
    if k == 6:
        return state_get(16)*turning_curvature(state_get(4))/RAD
    if k == 7:
        return state_get(20)
    var fault = active_circuit_fault()
    # Fixed warm-idle virtual bench. These are representative test points.
    if k == 8:
        return Float32(140 if fault == 1 else (-40 if fault == 2 else 85))
    if k == 9:
        return Float32(0.2 if fault == 3 else (4.95 if fault == 4 else 1.55))
    if k == 10:
        return Float32(fault)
    return state_get(16+k) if 1 <= k <= 3 else 0


@export("flint_frame")
def frame(dt: Float32,time: Float32) abi("C"):
    init()
    var state = RoadState(state_get(16),state_get(17),state_get(18),state_get(20),state_get(19))
    var remaining = min(Float32(0.25),max(Float32(0),dt))*state_get(8)
    # Illustrative power limitation for an active rail-pressure signal fault.
    var torque_scale = Float32(0.5) if active_circuit_fault() >= 3 else Float32(1)
    while remaining > 0:
        var step = min(remaining,Float32(1.0/120))
        state.step(step,state_get(0)>0.5,state_get(1),state_get(2),Int(state_get(3)),
                   Int(state_get(5)),state_get(6),state_get(7)>0.5,torque_scale)
        remaining -= step
    state_set(16,state.speed)
    state_set(17,state.rpm)
    state_set(18,state.distance)
    state_set(19,state.wheel)
    state_set(20,state.shaft)
    for i in range(4):
        var angle = state.shaft+(Float32(180) if i==1 or i==2 else Float32(0))
        var z = 1.43-Float32(i)*0.11
        var pin_x = -0.0469*sin(angle*RAD)
        var pin_y = 0.765+0.0469*cos(angle*RAD)
        var wrist_y = wrist(angle)
        set_position(state_get_int(40+i),0,wrist_y,z)
        set_position(state_get_int(44+i),pin_x*0.5,(pin_y+wrist_y)*0.5,z)
        set_rotation(state_get_int(44+i),0,0,det_atan2(pin_x,wrist_y-pin_y)/RAD)
    set_rotation(state_get_int(48),0,0,state.shaft)
    # Both cams and the two equal-size timing pulleys turn once per engine cycle.
    for slot in range(49,53):
        set_rotation(state_get_int(slot),0,0,state.shaft*0.5)
