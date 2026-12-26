"""Run the original model's slider-crank mechanism in the exported Flint scene."""
from std.math import floor, max, min
from flint.core.detmath import det_exp
from flint.sketch.browser import find_draw, set_position, set_rotation, state_get, state_set, state_get_int, state_set_int
from flint.sketch.browser_lights import set_sun_shadow
from kinematics import cylinder_z, journal_z, linkage, pulley_radius

comptime INITIALIZED = 0
comptime RUNNING = 1
comptime SETPOINT = 2
comptime TIME_SCALE = 3
comptime SHAFT_RPM = 4
comptime CYCLE_ANGLE = 5
comptime PULLEY_CONTROLS = 16
comptime LOBE_CONTROLS = 22
comptime PISTONS = 64
comptime RODS = 76
comptime WEBS = 88
comptime PINS = 100
comptime PULLEY_ANGLES = 48


def initialize():
    if state_get(INITIALIZED) == 0:
        _ = set_sun_shadow(0, 1.45, 0, 5.5, 0.55)
        state_set(SETPOINT, 1200)
        state_set(TIME_SCALE, 1)
        for i in range(12):
            state_set_int(PISTONS+i, find_draw("Piston",i))
            state_set_int(RODS+i, find_draw("Connecting rod",i))
            state_set_int(WEBS+i, find_draw("Counterweight",i))
        for i in range(6):
            state_set_int(PINS+i, find_draw("Crankpin",i))
            state_set_int(PULLEY_CONTROLS+i, find_draw("Pulley face",i))
        for i in range(24):
            state_set_int(LOBE_CONTROLS+i, find_draw("Cam lobe",i))
        state_set(INITIALIZED, 1)


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    initialize()
    if key == 0:
        state_set(RUNNING, Float32(1) if value > 0 else Float32(0))
    elif key == 1:
        state_set(SETPOINT, min(Float32(7800), max(Float32(900), value)))
    elif key == 2:
        state_set(TIME_SCALE, min(Float32(1), max(Float32(0.001), value)))


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    return state_get(CYCLE_ANGLE) if key == 1 else state_get(SHAFT_RPM)


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    initialize()
    var rpm = state_get(SHAFT_RPM)
    var target = state_get(SETPOINT) * state_get(RUNNING)
    if rpm == 0 and target == 0:
        return
    # Clamp long gaps when a phone returns from a suspended tab.
    var step = min(Float32(0.25), max(Float32(0), dt))
    var previous = rpm
    rpm += (target - rpm) * (1-det_exp(-step * 5))
    if target == 0 and rpm < 1:
        rpm = 0
    var delta = (rpm + previous) * 3 * step * state_get(TIME_SCALE)
    var angle = state_get(CYCLE_ANGLE) + delta
    angle -= floor(angle / 720) * 720
    state_set(SHAFT_RPM, rpm)
    state_set(CYCLE_ANGLE, angle)
    for i in range(12):
        var pose = linkage(i, angle)
        var z = cylinder_z(i)
        set_position(state_get_int(PISTONS+i), pose.wrist_x, pose.wrist_y, z)
        set_position(state_get_int(RODS+i), (pose.pin_x + pose.wrist_x) * 0.5,
                     (pose.pin_y + pose.wrist_y) * 0.5, z)
        set_rotation(state_get_int(RODS+i), 0, 0, pose.rod_deg - linkage(i, 0).rod_deg)
        set_rotation(state_get_int(WEBS+i), 0, 0, -angle)
        if i % 2 == 0:
            set_position(state_get_int(PINS+i//2), pose.pin_x, pose.pin_y, journal_z(i // 2))
    # A non-integral pulley ratio does not return to its starting angle after
    # a four-stroke cycle. Advance each pulley by the unwrapped shaft increment.
    for i in range(6):
        var turn = state_get(PULLEY_ANGLES + i) + delta * pulley_radius(0) / pulley_radius(i)
        turn -= floor(turn / 360) * 360
        state_set(PULLEY_ANGLES + i, turn)
        var draw = state_get_int(PULLEY_CONTROLS + i)
        if draw >= 0:
            set_rotation(draw, 0, 0, -turn)
    for i in range(24):
        var draw = state_get_int(LOBE_CONTROLS + i)
        if draw >= 0:
            set_rotation(draw, 0, 0, -angle * 0.5)
