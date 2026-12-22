"""Direct wasm32 controls for the two celestial instruments and their lights."""
from flint.core.detmath import det_sin
from flint.sketch.browser import (
    find_draw, set_rotation, set_emission, state_set_int, state_get_int, state_get, state_set,
)
from flint.sketch.browser_lights import set_point_light


@export("flint_control")
def control(key: Int32, value: Float32) abi("C"):
    if key == 0:
        state_set_int(0, find_draw("Crown"))
        state_set_int(1, find_draw("Orrery"))
        state_set_int(2, find_draw("Ember"))
    if key == 0 or key == 1:
        state_set(3, value)
        for i in range(7):
            _ = set_point_light(
                1+i, 0, 8.4, 5+Float32(i)*8, 1, .48, .17, 28*value, 8
            )
    if key == 2:
        state_set(4, value)


@export("flint_read")
def read(key: Int32) abi("C") -> Float32:
    if key < 0 or key > 5:
        return -1
    if key < 3:
        return Float32(state_get_int(Int(key)))
    return state_get(Int(key))


@export("flint_frame")
def frame(dt: Float32, time: Float32) abi("C"):
    _ = time
    if state_get(4) > 0:
        return
    var t = state_get(5) + dt
    state_set(5, t)
    set_rotation(state_get_int(0), 0, 18*det_sin(t*.31), 5*t)
    set_rotation(state_get_int(1), 12*t, -25*t, 0)
    var warm = state_get(3)
    var flicker = 1 + .1*det_sin(2*t)
    set_emission(state_get_int(2), (1+3*warm)*flicker, 2.8, 8-6*warm)
    _ = set_point_light(0, 0, 9.6, -5, .16+.84*warm, .75-.34*warm, 1-.91*warm, 125*flicker, 15)
